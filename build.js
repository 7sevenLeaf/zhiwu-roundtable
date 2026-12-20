import { copyFile, mkdir } from 'node:fs/promises';
import { assets } from './assets.js';

const output = new URL('./dist/', import.meta.url);
await mkdir(output, { recursive: true });
await Promise.all([...assets.keys()].map(file =>
  copyFile(new URL(file, import.meta.url), new URL(file, output))
));
console.log('Built ' + assets.size + ' static files in dist/.');
