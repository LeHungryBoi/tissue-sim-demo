#!/usr/bin/env node
/**
 * CLI bridge to the running Blender GUI through the "MCP for Blender" addon
 * socket server (this machine's addon preference port is 9877; override with
 * --port or BLENDER_MCP_PORT). No MCP client needed.
 *
 * Usage:
 *   node tools/blender/blender-rpc.mjs ping
 *   node tools/blender/blender-rpc.mjs info
 *   node tools/blender/blender-rpc.mjs exec "import bpy; print(len(bpy.data.objects))"
 *   node tools/blender/blender-rpc.mjs exec --file path/to/script.py   (- reads stdin)
 *   node tools/blender/blender-rpc.mjs shot .playwright-cli/blender/view.png [--max 1400]
 *   node tools/blender/blender-rpc.mjs raw '{"type":"get_scene_info","params":{}}'
 *   echo '{"type":"ping"}' | node tools/blender/blender-rpc.mjs raw -
 *
 * Options: --port <n> (or BLENDER_MCP_PORT, default 9877), --timeout <ms> (default 180000)
 */
import net from 'node:net';
import fs from 'node:fs';
import path from 'node:path';

function parseArgs(argv) {
  const opts = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') opts.port = Number(argv[++i]);
    else if (a === '--timeout') opts.timeout = Number(argv[++i]);
    else if (a === '--max') opts.max = Number(argv[++i]);
    else if (a === '--file') opts.file = argv[++i];
    else opts._.push(a);
  }
  return opts;
}

function send(command, { port, timeout }) {
  return new Promise((resolve, reject) => {
    const socket = net.connect(port, '127.0.0.1');
    const chunks = [];
    let done = false;
    const finish = (err, value) => {
      if (done) return;
      done = true;
      socket.destroy();
      err ? reject(err) : resolve(value);
    };
    socket.setTimeout(timeout, () => finish(new Error(`timed out after ${timeout}ms (is the Blender GUI open with the MCP server running?)`)));
    socket.on('connect', () => socket.write(JSON.stringify(command)));
    socket.on('data', (c) => {
      chunks.push(c);
      // Responses are one JSON object; try parsing as soon as it is complete.
      try {
        finish(null, JSON.parse(Buffer.concat(chunks).toString('utf8')));
      } catch {
        /* incomplete, keep reading */
      }
    });
    socket.on('error', (e) => finish(new Error(`cannot reach Blender MCP server on 127.0.0.1:${port}: ${e.message}`)));
    socket.on('close', () => finish(new Error('connection closed before a complete response arrived')));
  });
}

const opts = parseArgs(process.argv.slice(2));
const port = opts.port || Number(process.env.BLENDER_MCP_PORT) || 9877;
const timeout = opts.timeout || 180000;
const [cmd, ...rest] = opts._;

let command;
if (cmd === 'ping') command = { type: 'ping', params: {} };
else if (cmd === 'info') command = { type: 'get_scene_info', params: {} };
else if (cmd === 'snapshot') command = { type: 'get_world_state_snapshot', params: {} };
else if (cmd === 'obj') command = { type: 'get_object_info', params: { name: rest[0] } };
else if (cmd === 'exec') {
  const code = opts.file ? (opts.file === '-' ? fs.readFileSync(0, 'utf8') : fs.readFileSync(opts.file, 'utf8')) : rest.join(' ');
  if (!code) {
    console.error('exec needs inline python code or --file <script.py>');
    process.exit(2);
  }
  command = { type: 'execute_code', params: { code } };
} else if (cmd === 'shot') {
  const out = rest[0];
  if (!out) {
    console.error('shot needs an output path, e.g. .playwright-cli/blender/view.png');
    process.exit(2);
  }
  const abs = path.resolve(out);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  const ext = path.extname(abs).slice(1).toLowerCase() || 'png';
  command = { type: 'get_viewport_screenshot', params: { filepath: abs, max_size: opts.max || 1400, format: ext } };
} else if (cmd === 'raw') {
  const src = rest[0] === '-' ? fs.readFileSync(0, 'utf8') : rest.join(' ');
  try {
    command = JSON.parse(src);
  } catch (e) {
    console.error('raw expects valid JSON: ' + e.message);
    process.exit(2);
  }
} else {
  console.error(fs.readFileSync(new URL(import.meta.url)).toString().split('*/')[0].replace(/^#!.*\n\/\*\*?/, '').trim());
  process.exit(2);
}

try {
  const res = await send(command, { port, timeout });
  if (res.status === 'error') {
    console.error(res.message || JSON.stringify(res));
    process.exit(1);
  }
  const result = res.result !== undefined ? res.result : res;
  if (cmd === 'ping' && result && typeof result === 'object' && 'pong' in result) {
    console.log('pong');
  } else if (cmd === 'exec') {
    if (result && typeof result === 'object' && 'result' in result) {
      process.stdout.write(String(result.result || '').replace(/\s+$/, '') + '\n');
    } else {
      console.log(JSON.stringify(result, null, 2));
    }
  } else {
    console.log(JSON.stringify(result, null, 2));
  }
} catch (e) {
  console.error(e.message);
  process.exit(1);
}
