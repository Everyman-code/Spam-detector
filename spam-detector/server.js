const http = require('http');
const fs = require('fs');
const path = require('path');
const { trainAndSave, loadModel, predictMessage } = require('./backend/model');

const ROOT = __dirname;
const FRONTEND_DIR = path.join(ROOT, 'frontend');
const PORT = 5000;

let model = loadModel();
if (!model) {
  console.log('No saved model found. Training JavaScript model now...');
  model = trainAndSave(false);
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data, null, 2);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type'
  });
  res.end(body);
}

function serveFile(res, filePath) {
  const ext = path.extname(filePath).toLowerCase();
  const types = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8'
  };

  fs.readFile(filePath, (err, content) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('File not found');
      return;
    }
    res.writeHead(200, { 'Content-Type': types[ext] || 'application/octet-stream' });
    res.end(content);
  });
}

function readRequestBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', chunk => {
      body += chunk.toString();
      if (body.length > 1_000_000) {
        reject(new Error('Request body too large'));
        req.destroy();
      }
    });
    req.on('end', () => resolve(body));
    req.on('error', reject);
  });
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type'
      });
      res.end();
      return;
    }

    if (req.method === 'POST' && req.url === '/api/predict') {
      const rawBody = await readRequestBody(req);
      const data = rawBody ? JSON.parse(rawBody) : {};
      const message = String(data.message || '').trim();

      if (!message) {
        sendJson(res, 400, { error: 'Please enter a message first.' });
        return;
      }

      sendJson(res, 200, predictMessage(model, message));
      return;
    }

    if (req.method === 'POST' && req.url === '/api/retrain') {
      model = trainAndSave(true);
      sendJson(res, 200, { status: 'Model retrained successfully.' });
      return;
    }

    if (req.method === 'GET') {
      const safeUrl = req.url === '/' ? '/index.html' : decodeURIComponent(req.url.split('?')[0]);
      const requestedPath = path.normalize(path.join(FRONTEND_DIR, safeUrl));

      if (!requestedPath.startsWith(FRONTEND_DIR)) {
        sendJson(res, 403, { error: 'Forbidden' });
        return;
      }

      serveFile(res, requestedPath);
      return;
    }

    sendJson(res, 404, { error: 'Route not found' });
  } catch (error) {
    sendJson(res, 500, { error: error.message || 'Server error' });
  }
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`JavaScript spam detector running on http://127.0.0.1:${PORT}/`);
  console.log('Keep this Terminal open while using the website.');
});
