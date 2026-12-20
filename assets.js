const scripts = ['app', 'chart', 'model', 'fixtures', 'storage', 'i18n'];

export const assets = new Map([
  ['index.html', 'text/html'],
  ['styles.css', 'text/css'],
  ...scripts.map(name => [name + '.js', 'text/javascript']),
]);
