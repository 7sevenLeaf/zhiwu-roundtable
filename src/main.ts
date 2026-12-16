import '@fontsource-variable/geist'
import '@fontsource/ma-shan-zheng'
import { Capacitor } from '@capacitor/core'
import { mountPhonePreview } from './preview'
import './style.css'

const localPreview = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
const projection = new URLSearchParams(location.search).get('view') === 'desktop'
if (window === window.top && localPreview && !Capacitor.isNativePlatform() && !projection && innerWidth > 480) {
  mountPhonePreview()
} else {
  void import('./bootstrap')
}
