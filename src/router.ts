import { createRouter, createWebHashHistory } from 'vue-router'
import { getLastRoundtable, onboardingState } from './services/onboarding'

export const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    {
      path: '/',
      redirect: () => {
        if (onboardingState.hasSeenIntro) {
          const last = getLastRoundtable()
          if (last) return last
        }
        return { name: 'setup' }
      },
    },
    {
      path: '/setup',
      name: 'setup',
      component: () => import('./features/setup/SetupPage.vue'),
      meta: { title: '新建圆桌' },
    },
    {
      path: '/projects',
      name: 'projects',
      component: () => import('./features/projects/ProjectsPage.vue'),
      meta: { title: '项目' },
    },
    {
      path: '/interviews/:mode(live|replay|local)/:id',
      name: 'interview',
      component: () => import('./features/interview/InterviewPage.vue'),
      props: true,
      meta: { title: '圆桌对话' },
    },
    {
      path: '/interviews/:mode(live|replay|local)/:id/result',
      name: 'result',
      component: () => import('./features/result/ResultPage.vue'),
      props: true,
      meta: { title: '访谈结果' },
    },
    { path: '/:pathMatch(.*)*', redirect: { name: 'setup' } },
  ],
  scrollBehavior: (to, _from, savedPosition) => {
    const turn = to.hash.startsWith('#turn-') ? document.getElementById(to.hash.slice(1)) : null
    return turn ? { el: turn, top: 80 } : savedPosition ?? { top: 0 }
  },
})

router.afterEach((to) => {
  document.title = `${to.meta.title} · 智晤圆桌`
})
