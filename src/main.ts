import '@fontsource-variable/geist'
import '@fontsource/ma-shan-zheng'
import { createApp } from 'vue'
import App from './App.vue'
import { router } from './router'
import './style.css'

createApp(App).use(router).mount('#app')
