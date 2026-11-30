import { createRouter, createWebHashHistory } from 'vue-router'

export const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', redirect: { name: 'setup' } },
    {
      path: '/setup',
      name: 'setup',
      component: () => import('./features/setup/SetupPage.vue'),
      meta: { title: '访谈配置' },
    },
    {
      path: '/interviews/:mode(live|replay)/:id',
      name: 'interview',
      component: () => import('./features/interview/InterviewPage.vue'),
      props: true,
      meta: { title: '圆桌访谈' },
    },
    {
      path: '/interviews/:mode(live|replay)/:id/result',
      name: 'result',
      component: () => import('./features/result/ResultPage.vue'),
      props: true,
      meta: { title: '访谈结果' },
    },
    { path: '/:pathMatch(.*)*', redirect: { name: 'setup' } },
  ],
  scrollBehavior: (_to, _from, savedPosition) => savedPosition ?? { top: 0 },
})

router.afterEach((to) => {
  document.title = `${to.meta.title} · 智晤圆桌`
})
