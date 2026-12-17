<script setup lang="ts">
import { computed } from 'vue'
import type { RoleSnapshot, SessionSnapshot } from '../domain/interview'
import { speechParts } from '../domain/speech'

const props = defineProps<{
  snapshot: SessionSnapshot & { convergenceNote?: string }
  roles: RoleSnapshot[]
}>()

const config = computed(() => props.snapshot.config)
const progress = computed(() => props.snapshot.progress)
const completed = computed(() => props.snapshot.status === 'completed')
const topics = computed(() => [...new Set(progress.value.coveredTopics)])
const conclusions = computed(() => {
  const teachers = new Map(props.roles.filter(role => role.type === 'teacher').map(role => [role.id, role.name]))
  return props.snapshot.turns.flatMap(turn => {
    const teacher = teachers.get(turn.roleId)
    if (!teacher) return []
    const action = speechParts(turn.text, false).find(part => part.kind === '结论')
    return action ? [{ seq: turn.seq, teacher, text: action.text }] : []
  })
})
</script>

<template>
  <dl class="progress-grid">
    <div class="progress-topic speech-part" data-kind="讨论">
      <dt>{{ completed ? '最后议题' : '当前议题' }}</dt>
      <dd>{{ progress.currentTopic || '尚未开始' }}</dd>
    </div>
    <div class="progress-count liquid-glass">
      <dt>剩余话轮</dt>
      <dd><strong>{{ completed ? 0 : progress.remainingTurns }}</strong> 轮</dd>
    </div>
    <div class="progress-wide liquid-glass">
      <dt>访谈背景</dt>
      <dd>
        <span class="progress-profile">{{ config.major }} · {{ config.grade }} 年级 · 每周 {{ config.weeklyHours }} 小时</span>
        <p>{{ config.goal }}</p>
        <details v-if="config.background || config.courses?.length || config.constraints?.length">
          <summary>学生经历与条件</summary>
          <p v-if="config.background">{{ config.background }}</p>
          <p v-if="config.courses?.length">已修课程 · {{ config.courses.join('、') }}</p>
          <p v-if="config.constraints?.length">限制条件 · {{ config.constraints.join('、') }}</p>
        </details>
      </dd>
    </div>
    <div v-if="topics.length" class="progress-wide liquid-glass">
      <dt>已讨论主题</dt>
      <dd class="progress-topics">
        <span v-for="topic in topics" :key="topic">{{ topic }}</span>
      </dd>
    </div>
    <div v-if="conclusions.length" class="progress-wide speech-part" data-kind="结论">
      <dt>阶段结论</dt>
      <dd v-for="item in conclusions" :key="item.seq">
        <span class="progress-source">{{ item.teacher }} · 第 {{ item.seq }} 轮</span>
        <p>{{ item.text }}</p>
      </dd>
    </div>
    <div v-if="progress.openQuestions.length" class="progress-wide speech-part" data-kind="问题">
      <dt>{{ completed ? '待核实问题' : '待澄清问题' }}</dt>
      <dd>
        <ul class="plain-list">
          <li v-for="question in progress.openQuestions" :key="question">{{ question }}</li>
        </ul>
      </dd>
    </div>
    <div v-if="snapshot.convergenceNote" class="progress-wide liquid-glass">
      <dt>结束说明</dt>
      <dd>{{ snapshot.convergenceNote }}</dd>
    </div>
  </dl>
</template>
