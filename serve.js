import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';

import { assets } from './assets.js';

const root = new URL(process.argv.includes('--dist') ? './dist/' : './', import.meta.url);
const port = Number(process.env.PORT || 4173);
createServer(async (request, response) => {
  const path = request.url.split('?')[0];
  const file = path === '/' ? 'index.html' : path.slice(1);
  const mime = assets.get(file);
  if (!mime) {
    response.writeHead(404).end();
    return;
  }
  try {
    const body = await readFile(new URL(file, root));
    response.writeHead(200, { 'Content-Type': mime + '; charset=utf-8', 'Cache-Control': 'no-store' });
    response.end(body);
  } catch {
    response.writeHead(500).end();
  }
}).listen(port, '127.0.0.1', () => console.log('RoundTable at http://127.0.0.1:' + port));
