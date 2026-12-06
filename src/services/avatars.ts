import type { RoleSnapshot } from '../domain/interview'
import student from '../assets/avatars/student.png'
import teacherResearch from '../assets/avatars/teacher-research.png'
import teacherEngineering from '../assets/avatars/teacher-engineering.png'
import teacherPostgrad from '../assets/avatars/teacher-postgrad.png'
import teacherCareer from '../assets/avatars/teacher-career.png'

const byRoleId: Record<string, string> = {
  stu: student,
  'stu-default': student,
  res: teacherResearch,
  'teacher-research': teacherResearch,
  eng: teacherEngineering,
  'teacher-engineering': teacherEngineering,
  'teacher-postgrad': teacherPostgrad,
  'teacher-career': teacherCareer,
  T01_positioning: teacherPostgrad,
  T02_recommendation: teacherPostgrad,
  T03_exam: teacherEngineering,
  T04_cross: teacherCareer,
  T05_research: teacherResearch,
  T06_interview: teacherResearch,
  T07_advisor: teacherPostgrad,
  T08_phd: teacherResearch,
  T09_career: teacherCareer,
  T10_wellbeing: teacherPostgrad,
}

// 实时目录下发的新角色没有本地画像时回退到文字头像。
export function avatarImage(role: RoleSnapshot | undefined) {
  return role ? byRoleId[role.id] : undefined
}
