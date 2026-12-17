const order = ['问题', '讨论', '结论'] as const
type Kind = typeof order[number]

export interface SpeechPart {
  kind: Kind
  text: string
}

const question = /[?？]|^(?:问题|提问|追问)[：:]|^(?:请问|想请教|我想知道|我想比较|想听听|如何|怎样|能否|是否)|核心困惑是/
const advice = /(?:^|[，,：:]\s*)(?:我建议|建议|结论|行动建议|下一步|最好|优先|不妨|先做|先试|先把|先用|先尝试|请先|务必|不要|不建议|要把|再根据)|建议先|可以先|优先考虑/

function classify(sentence: string, student: boolean): Kind {
  if (question.test(sentence)) return '问题'
  if (!student && advice.test(sentence)) return '结论'
  return '讨论'
}

function classifyParts(text: string, student: boolean): SpeechPart[] {
  const parts: SpeechPart[] = []
  for (const sentence of text.split(/(?<=[。！？!?；\n][”」]?)(?=[^。！？!?；\n”」])/u)) {
    const kind = classify(sentence.trim(), student)
    const previous = parts.at(-1)
    if (previous && (previous.kind === kind || !sentence.trim())) previous.text += sentence
    else parts.push({ kind, text: sentence })
  }
  // A request can be phrased as a statement, especially in the initial brief.
  if (student && parts.length === 1 && /请|想|困惑|纠结|怎么|如何|哪[些个]|能否|是否/.test(text)) {
    parts[0].kind = '问题'
  }
  return parts
}

export function speechParts(text: string, student: boolean): SpeechPart[] {
  const parts = classifyParts(text, student)
  const blocks: SpeechPart[] = []
  for (const kind of order) {
    const group = parts.filter(part => part.kind === kind)
    if (group.length) blocks.push({ kind, text: group.map(part => part.text).join('\n') })
  }
  return blocks
}

export function recommendationParts(text: string, headline?: string): SpeechPart[] {
  const parts = classifyParts(text, false)
  const action = parts.find(part => part.kind === '结论')
  if (headline && !text.replace(/\s+/g, ' ').includes(headline)) {
    return [{ kind: '结论', text: headline }, ...parts]
  }
  if (action) return [action, ...parts.filter(part => part !== action)]
  if (parts.length === 1 && parts[0].kind === '讨论' && !/[。！？!?；]\s*\S/.test(text.trim())) parts[0].kind = '结论'
  return parts
}
