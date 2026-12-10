"""Transactional persistence for domestic admissions sessions."""
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from .substrate.causal_graph import SharedCausalGraph
from .substrate.world_model import SharedWorldModel, StudentTwin


def _migrate_v1(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS mvp_sessions (
            user_id TEXT, session_id TEXT, world TEXT NOT NULL, graph TEXT NOT NULL,
            generation TEXT, generation_at REAL, PRIMARY KEY(user_id, session_id)
        );
        CREATE TABLE IF NOT EXISTS mvp_utterances (
            id TEXT PRIMARY KEY, user_id TEXT, session_id TEXT, kind TEXT,
            text TEXT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS mvp_results (
            id TEXT PRIMARY KEY, user_id TEXT, session_id TEXT, result TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mvp_twins (
            user_id TEXT PRIMARY KEY, twin TEXT NOT NULL, updated_at REAL
        );
    """)


def _migrate_v2(db):
    # 兼容旧库：补充回合租约时间，供跨进程抢占判断。
    columns = {row[1] for row in db.execute("PRAGMA table_info(mvp_sessions)")}
    if "generation_at" not in columns:
        db.execute("ALTER TABLE mvp_sessions ADD COLUMN generation_at REAL")
    db.executescript("""
        CREATE INDEX IF NOT EXISTS idx_mvp_utterances_session
            ON mvp_utterances(user_id, session_id);
        CREATE INDEX IF NOT EXISTS idx_mvp_results_session
            ON mvp_results(user_id, session_id);
    """)


def _migrate_v3(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS mvp_idempotency (
            user_id TEXT NOT NULL, key TEXT NOT NULL, endpoint TEXT NOT NULL,
            request_hash TEXT NOT NULL, body TEXT NOT NULL, created_at REAL,
            PRIMARY KEY(user_id, key)
        );
    """)


def _migrate_v4(db):
    # 记录结果落库时间，供按保留期清扫旧回合。
    columns = {row[1] for row in db.execute("PRAGMA table_info(mvp_results)")}
    if "created_at" not in columns:
        db.execute("ALTER TABLE mvp_results ADD COLUMN created_at REAL")
    db.executescript("""
        CREATE INDEX IF NOT EXISTS idx_mvp_idempotency_created
            ON mvp_idempotency(created_at);
        CREATE INDEX IF NOT EXISTS idx_mvp_results_created
            ON mvp_results(created_at);
    """)


MIGRATIONS = ((1, _migrate_v1), (2, _migrate_v2), (3, _migrate_v3), (4, _migrate_v4))


class SQLiteSessionStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            # WAL 提升读写并发，busy_timeout 避免多进程写入直接报 database is locked。
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.commit()
        self.schema_version = self._migrate()

    def _connect(self, timeout=5):
        db = sqlite3.connect(self.path, timeout=timeout)
        db.execute("PRAGMA busy_timeout = 5000")
        return db

    def _migrate(self):
        """顺序执行未应用的迁移；以 PRAGMA user_version 记录版本，可重复启动。"""
        with closing(self._connect()) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            for target, step in MIGRATIONS:
                if version >= target:
                    continue
                step(db)
                db.execute(f"PRAGMA user_version = {int(target)}")
                db.commit()
                version = target
            return version

    def healthy(self):
        with closing(self._connect()) as db:
            db.execute("SELECT 1").fetchone()
        return True

    @contextmanager
    def transaction(self):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def load(self, db, key):
        row = db.execute("SELECT world, graph, generation FROM mvp_sessions WHERE user_id=? AND session_id=?", key).fetchone()
        if not row:
            return SharedWorldModel(session_id=key[1]), SharedCausalGraph(), None
        return SharedWorldModel.model_validate_json(row[0]), SharedCausalGraph.model_validate_json(row[1]), row[2]

    def save(self, db, key, world, graph, generation):
        db.execute("""INSERT INTO mvp_sessions(user_id, session_id, world, graph, generation, generation_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, session_id) DO UPDATE SET world=excluded.world,
            graph=excluded.graph, generation=excluded.generation,
            generation_at=excluded.generation_at""",
            (*key, world.model_dump_json(), graph.model_dump_json(), generation,
             time.time() if generation else None))

    def active_turn(self, db, key, ttl):
        """返回租约内仍在进行的回合 ID；超过租约的僵尸回合视为失效。"""
        row = db.execute(
            "SELECT generation, generation_at FROM mvp_sessions WHERE user_id=? AND session_id=?", key
        ).fetchone()
        if row and row[0] is not None and (row[1] is None or time.time() - row[1] < ttl):
            return row[0]
        return None

    def claim(self, db, key, world, graph, generation, ttl):
        """在同一事务内原子抢占回合；存在未过期的进行中回合时返回 False。"""
        if self.active_turn(db, key, ttl):
            return False
        self.save(db, key, world, graph, generation)
        return True

    def load_twin(self, db, user_id):
        """读取用户的数据分身；首次使用返回空的初始分身。"""
        row = db.execute("SELECT twin FROM mvp_twins WHERE user_id=?", (user_id,)).fetchone()
        return StudentTwin.model_validate_json(row[0]) if row else StudentTwin(user_id=user_id)

    def snapshot_twin(self, user_id):
        """只读读取用户数据分身，避免 GET 请求获取写锁（BEGIN IMMEDIATE）。"""
        with closing(self._connect()) as db:
            return self.load_twin(db, user_id)

    def save_twin(self, db, twin):
        db.execute(
            """INSERT INTO mvp_twins(user_id, twin, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET twin=excluded.twin, updated_at=excluded.updated_at""",
            (twin.user_id, twin.model_dump_json(), twin.updated_at),
        )

    def merge_twin(self, db, user_id, world, kind, summary):
        """把会话进展并入数据分身，保证跨会话持续更新。"""
        twin = self.load_twin(db, user_id)
        twin.merge(world, kind, summary)
        self.save_twin(db, twin)
        return twin

    @staticmethod
    def append(db, key, kind, text):
        ident = "UTT_" + uuid4().hex
        db.execute("INSERT INTO mvp_utterances(id,user_id,session_id,kind,text) VALUES(?,?,?,?,?)",
                   (ident, *key, kind, text))
        return ident

    def exists(self, key) -> bool:
        """Read-only check whether a session exists without auto-creating an empty row (P2-4)."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT 1 FROM mvp_sessions WHERE user_id=? AND session_id=? LIMIT 1",
                key,
            ).fetchone()
            if row:
                return True
            utt = db.execute(
                "SELECT 1 FROM mvp_utterances WHERE user_id=? AND session_id=? LIMIT 1",
                key,
            ).fetchone()
            return utt is not None

    def snapshot(self, key):
        with closing(self._connect()) as db:
            return self.load(db, key)

    def results(self, key):
        """按落库顺序返回会话的回合结果，供结构化样本导出。"""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT result FROM mvp_results WHERE user_id=? AND session_id=? ORDER BY rowid", key
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def list_user_sessions(self, user_id: str, *, limit: int = 50) -> list[str]:
        """列出指定用户已持久化的会话 ID 列表，供结构化数据集制备管道消费。"""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT session_id FROM mvp_sessions WHERE user_id=? ORDER BY rowid DESC LIMIT ?",
                (user_id, max(1, min(500, int(limit)))),
            ).fetchall()
        return [str(r[0]) for r in rows]

    def resolve_utterance(self, key, ident):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT kind, text, timestamp FROM mvp_utterances WHERE user_id=? AND session_id=? AND id=?",
                (*key, ident),
            ).fetchone()
        return dict(zip(("kind", "text", "timestamp"), row)) if row else None

    def idem_get(self, user_id, key, *, ttl: float | None = 86400):
        """读取幂等键已落库的响应，校验 TTL 过期时间，用于安全重放。"""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT endpoint, request_hash, body, created_at FROM mvp_idempotency WHERE user_id=? AND key=?",
                (user_id, key),
            ).fetchone()
        if not row:
            return None
        endpoint, request_hash, body, created_at = row
        if ttl is not None and ttl > 0 and created_at is not None and (time.time() - float(created_at)) > ttl:
            return None
        return {"endpoint": endpoint, "request_hash": request_hash, "body": body}

    def idem_put(self, user_id, key, endpoint, request_hash, body):
        with self.transaction() as db:
            db.execute("""INSERT INTO mvp_idempotency(user_id, key, endpoint, request_hash, body, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, key) DO UPDATE SET endpoint=excluded.endpoint,
                request_hash=excluded.request_hash, body=excluded.body, created_at=excluded.created_at""",
                (user_id, key, endpoint, request_hash,
                 json.dumps(body, ensure_ascii=False), time.time()))

    def commit_result(self, key, generation, world, graph, result):
        with self.transaction() as db:
            _, _, current = self.load(db, key)
            if current != generation:
                return False
            self.save(db, key, world, graph, None)
            db.execute("INSERT INTO mvp_results(id,user_id,session_id,result,created_at) VALUES(?,?,?,?,?)",
                       (generation, *key, result.model_dump_json(), time.time()))
            # 回合成功落库后同步数据分身，保证画像、里程碑与陪伴记忆持续累积。
            self.merge_twin(db, key[0], world, "turn",
                            f"完成一轮咨询（{result.stop_reason}）：{result.final_reply[:100]}")
            return True

    def commit_timeout(self, key, generation, result):
        """安全落库超时兜底结果：复用库内已持久化快照，避免跨线程读取正在修改的 world/graph，且不污染学生分身记忆。"""
        with self.transaction() as db:
            saved_world, saved_graph, current = self.load(db, key)
            if current != generation:
                return False
            self.save(db, key, saved_world, saved_graph, None)
            db.execute("INSERT INTO mvp_results(id,user_id,session_id,result,created_at) VALUES(?,?,?,?,?)",
                       (generation, *key, result.model_dump_json(), time.time()))
            return True

    def cancel(self, key, generation):
        with self.transaction() as db:
            world, graph, current = self.load(db, key)
            if current == generation:
                self.save(db, key, world, graph, None)

    def cleanup(self, *, idempotency_ttl=86400, retention=30 * 86400, now=None):
        """清理过期幂等键与超出保留期的旧回合记录，返回各表删除行数。"""
        moment = time.time() if now is None else now
        with self.transaction() as db:
            idem = db.execute(
                "DELETE FROM mvp_idempotency WHERE created_at IS NOT NULL AND created_at < ?",
                (moment - idempotency_ttl,),
            ).rowcount
            results = db.execute(
                "DELETE FROM mvp_results WHERE created_at IS NOT NULL AND created_at < ?",
                (moment - retention,),
            ).rowcount
            utterances = db.execute(
                "DELETE FROM mvp_utterances WHERE timestamp < datetime(?, 'unixepoch')",
                (moment - retention,),
            ).rowcount
        return {"idempotency": idem, "results": results, "utterances": utterances}
