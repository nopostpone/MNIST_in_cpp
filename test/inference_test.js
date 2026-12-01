const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');

const [executable, docs] = process.argv.slice(2);
const weights = JSON.parse(fs.readFileSync(path.join(docs, 'weights.json'), 'utf8'));
const html = fs.readFileSync(path.join(docs, 'index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

// Produce the pre-existing native binary layout from the checked-in model.
function checkpoint(params) {
  const length = 4 + params.reduce((size, param) => size + 8 + 4 * param.d.length, 0);
  const buffer = Buffer.alloc(length);
  const littleEndian = os.endianness() === 'LE';
  const writeInt = littleEndian ? 'writeInt32LE' : 'writeInt32BE';
  const writeFloat = littleEndian ? 'writeFloatLE' : 'writeFloatBE';
  let offset = buffer[writeInt](params.length, 0);
  for (const { r, c, d } of params) {
    offset = buffer[writeInt](r, offset);
    offset = buffer[writeInt](c, offset);
    for (const value of d) offset = buffer[writeFloat](value, offset);
  }
  return buffer;
}

async function pageFor(params, httpStatus = 200) {
  const elements = new Map();
  const canvasContext = {
    createImageData: (w, h) => ({ data: new Uint8Array(w * h * 4) }),
    putImageData() {},
  };
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, {
          getContext: () => canvasContext,
          addEventListener() {},
        });
      }
      return elements.get(id);
    },
  };
  const context = vm.createContext({
    document,
    fetch: async () => ({ ok: httpStatus === 200, status: httpStatus, json: async () => params }),
  });
  await vm.runInContext(script, context);
  return context;
}

async function main() {
  const workdir = fs.mkdtempSync(path.join(os.tmpdir(), 'mnist-inference-'));
  const bin = path.join(workdir, 'model_weights.bin');
  const json = path.join(workdir, 'weights.json');
  const model = checkpoint(weights);
  const run = (args, input) => {
    const result = spawnSync(executable, args, { cwd: workdir, encoding: 'utf8', input });
    if (result.error) throw result.error;
    return result;
  };
  const reject = (args, input) => {
    const result = run(args, input);
    assert.equal(result.status, 1, result.stderr);
    assert.equal(result.stdout, '');
    assert.match(result.stderr, /Error:|Usage:/);
  };

  try {
    const raw = Buffer.alloc(784);
    reject(['unexpected']);
    reject(['predict'], raw);
    reject(['export']);

    fs.writeFileSync(json, 'previous export');
    const corrupted = [
      model.subarray(0, model.length - 1),
      checkpoint(weights.slice(1)),
      checkpoint([{ ...weights[0], r: weights[0].r + 1 }, ...weights.slice(1)]),
      checkpoint([{ ...weights[0], d: [NaN, ...weights[0].d.slice(1)] }, ...weights.slice(1)]),
      Buffer.concat([model, Buffer.from([0])]),
    ];
    for (const invalid of corrupted) {
      fs.writeFileSync(bin, invalid);
      reject(['predict'], raw);
      reject(['export', 'weights.json']);
      assert.equal(fs.readFileSync(json, 'utf8'), 'previous export');
    }

    fs.writeFileSync(bin, model);
    reject(['predict'], Buffer.alloc(0));
    reject(['predict'], Buffer.alloc(783));
    const directory = path.join(workdir, 'directory');
    fs.mkdirSync(directory);
    reject(['export', 'directory']);
    assert.deepEqual(fs.readdirSync(workdir).sort(), ['directory', 'model_weights.bin', 'weights.json']);
    const exportResult = run(['export', 'weights.json']);
    assert.equal(exportResult.status, 0, exportResult.stderr);
    assert.equal(exportResult.stdout, '');
    const exported = JSON.parse(fs.readFileSync(json, 'utf8'));
    assert.deepEqual(checkpoint(exported), model);
    const standardExport = run(['export']);
    assert.equal(standardExport.status, 0, standardExport.stderr);
    assert.deepEqual(JSON.parse(standardExport.stdout), exported);

    for (const [params, status] of [
      [weights.slice(1), 200],
      [[{ ...weights[0], c: 10 }, ...weights.slice(1)], 200],
      [[{ ...weights[0], d: weights[0].d.slice(1) }, ...weights.slice(1)], 200],
      [[{ ...weights[0], d: [null, ...weights[0].d.slice(1)] }, ...weights.slice(1)], 200],
      [[{ ...weights[0], d: [1e100, ...weights[0].d.slice(1)] }, ...weights.slice(1)], 200],
      [exported, 404],
    ]) {
      const page = await pageFor(params, status);
      assert.equal(vm.runInContext('loaded', page), false);
      assert.match(page.document.getElementById('status').textContent, /Failed to load model/);
    }

    const page = await pageFor(exported);
    assert.equal(vm.runInContext('loaded', page), true);
    vm.runInContext('clearAll(); doPredict();', page);
    assert.match(page.document.getElementById('status').textContent, /before classifying/);
    assert.equal(page.document.getElementById('predBox').innerHTML, '?');
    assert.equal(vm.runInContext('history.length', page), 0);

    for (const stroke of [(x, y) => x === 13 || x === 14,
      (x, y) => x === y || y === 6, (x, y) => x === 7 || y === 23]) {
      const canvas = Array(784).fill(0);
      for (let y = 4; y < 25; ++y)
        for (let x = 4; x < 25; ++x)
          if (stroke(x, y)) canvas[y * 28 + x] = 255;
      page.raw = canvas;
      const processed = vm.runInContext('cropAndCenter(raw)', page);
      const input = Buffer.from(processed);
      page.input = processed;
      const js = vm.runInContext('forward(Float32Array.from(input, v => v / 255))', page);
      const first = run(['predict'], input);
      assert.equal(first.status, 0, first.stderr);
      for (let i = 0; i < 3; ++i) {
        const again = run(['predict'], input);
        assert.equal(again.status, 0, again.stderr);
        assert.equal(again.stdout, first.stdout);
      }
      const [prediction, ...probs] = first.stdout.trim().split(/\s+/).map(Number);
      assert.equal(probs.length, 10);
      assert.equal(prediction, js.indexOf(Math.max(...js)));
      for (let i = 0; i < 10; ++i)
        assert.ok(Math.abs(probs[i] - js[i]) < 1e-5, `class ${i} differs: ${probs[i]} vs ${js[i]}`);
    }
  } finally {
    fs.rmSync(workdir, { recursive: true, force: true });
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
