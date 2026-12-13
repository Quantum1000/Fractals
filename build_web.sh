#!/usr/bin/env bash
set -euo pipefail

# Build a standalone static web bundle in ./dist (deployable to GitHub Pages, Netlify, Cloudflare Pages, etc.)
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

echo "==> Building Fractals (wasm32-unknown-unknown, release)..."
cargo build --release --target wasm32-unknown-unknown --bin Fractals

mkdir -p dist

echo "==> Running wasm-bindgen..."
wasm-bindgen \
    --out-dir dist \
    --out-name fractals \
    --target web \
    --no-typescript \
    target/wasm32-unknown-unknown/release/Fractals.wasm

if command -v wasm-opt >/dev/null 2>&1; then
    echo "==> Optimizing WASM with wasm-opt -O2..."
    wasm-opt -O2 dist/fractals_bg.wasm -o dist/fractals_bg.wasm
fi

cat > dist/index.html <<'EOF'
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no" />
    <title>Fractal Generator</title>
    <style>
        html, body {
            margin: 0;
            padding: 0;
            width: 100%;
            height: 100%;
            overflow: hidden;
            background: #141418;
            color: #e2e8f0;
            font-family: system-ui, -apple-system, sans-serif;
        }
        canvas {
            width: 100%;
            height: 100%;
            display: block;
            touch-action: none;
        }
        #loading {
            position: fixed;
            inset: 0;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 14px;
            background: #141418;
            z-index: 10;
        }
        .spinner {
            width: 34px;
            height: 34px;
            border: 3px solid rgba(120, 225, 255, 0.22);
            border-top-color: #78e1ff;
            border-radius: 50%;
            animation: spin 0.85s linear infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div id="loading">
        <div class="spinner"></div>
        <div style="font-size:14px;opacity:0.85">Loading Fractal Generator…</div>
    </div>
    <canvas id="frac_canvas"></canvas>
    <script type="module">
        import init from './fractals.js';
        init().catch((err) => {
            const el = document.getElementById('loading');
            if (el) {
                el.innerHTML = `<div style="color:#ff8a80;font-family:monospace;padding:24px;max-width:640px">Failed to initialize WASM module:<br>${String(err)}</div>`;
            }
            console.error(err);
        });
    </script>
</body>
</html>
EOF

echo "==> Web bundle ready in ./dist/"
ls -lh dist/
