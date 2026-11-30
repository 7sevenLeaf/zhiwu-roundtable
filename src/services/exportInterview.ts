import { Capacitor } from '@capacitor/core'
import { Directory, Encoding, Filesystem } from '@capacitor/filesystem'
import { Share } from '@capacitor/share'
import type { InterviewExport } from '../domain/interview'

const folder = 'exports'
const expirationMs = 24 * 60 * 60 * 1000

export class ExportFileError extends Error {}

export async function shareInterview(file: InterviewExport) {
  const safeId = file.session.id.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64)
  const name = 'zhiwu-' + safeId + '-' + Date.now() + '.json'
  const data = JSON.stringify(file, null, 2) + '\n'
  if (!Capacitor.isNativePlatform()) {
    const url = URL.createObjectURL(new Blob([data], { type: 'application/json;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = name
    document.body.append(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 30000)
    return 'downloaded'
  }

  let uri: string
  try {
    const written = await Filesystem.writeFile({
      path: folder + '/' + name, directory: Directory.Cache, encoding: Encoding.UTF8, recursive: true, data,
    })
    uri = written.uri
  } catch {
    throw new ExportFileError('无法写入导出文件，请检查设备存储后重试。')
  }
  try {
    await Share.share({ dialogTitle: '分享访谈 JSON', files: [uri] })
    return 'shared'
  } catch (error) {
    const message = (error as { message?: string })?.message || String(error)
    if (/cancel(?:ed|led)/i.test(message)) return 'canceled'
    throw new ExportFileError('无法打开系统分享，请重试。')
  }
}

export async function clearExpiredExports() {
  if (!Capacitor.isNativePlatform()) return
  try {
    const { files } = await Filesystem.readdir({ path: folder, directory: Directory.Cache })
    const expired = files.filter((file) =>
      file.type === 'file' && /^zhiwu-[a-zA-Z0-9_-]+-\d+\.json$/.test(file.name) &&
      file.mtime !== undefined && Date.now() - file.mtime > expirationMs,
    )
    await Promise.allSettled(expired.map((file) => Filesystem.deleteFile({
      path: folder + '/' + file.name, directory: Directory.Cache,
    })))
  } catch {
    // The export directory is created on demand.
  }
}
