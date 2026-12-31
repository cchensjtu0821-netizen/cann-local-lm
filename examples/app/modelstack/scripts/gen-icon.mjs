#!/usr/bin/env node
/*
 * 模型坞 ModelDock — 品牌图标生成器（零第三方依赖，仅用 Node 内置 zlib/fs）
 * ============================================================================
 * 设计说明
 * ----------------------------------------------------------------------------
 * 概念：定制几何字母 M（ModelDock）+ 琥珀色本机基座/终端下划线。
 *       M 是品牌字母，也是 Model（模）的缩写；下方基座像模型停靠/运行的坞，
 *       也像终端光标，是图标中唯一的“正在运行”信号。两层信息、强剪影，
 *       缩小到 24px 仍是一个可辨认的字母形。
 *       新版改为深玉青渐变底 + 白色 M + 琥珀基座，保留品牌色系但轮廓完全不同。
 * 色板：主色 #0E6F63、深色 #0A4841、亮色 #158577、墨绿暗角 #06332F；
 *       M 由 #FFFFFF 渐变到 #D3EFE8；基座由 #FFD78E 渐变到 #E39B40。
 * 几何（1024 设计画布，以画布中心为原点）：
 *       M 左/右柱 x=±204，顶 y=-240，底 y=102，谷 y=34，笔画直径 88（圆端）；
 *       基座 448×72、圆角 36，位于 y=+206..+278；M 与基座间隙 60。
 *       全部图形位于 ±296 设计安全区内（非官方规范，待与 HarmonyOS 官方遮罩核对）；
 *       无投影/光晕溢出；layered 背景有 10% 内沿高光，提升深色桌面边缘辨识度。
 *       基座比 M 略窄、更薄，作为终端下划线/停靠坞，而不是按钮；已去掉落影。
 * 输出：
 *   AppScope/resources/base/media/{background,foreground}.png  1024×1024
 *   entry/src/main/resources/base/media/{background,foreground}.png 1024×1024
 *   entry/src/main/resources/base/media/startIcon.png           512×512（圆角独立底）
 *   entry/src/main/resources/base/media/brand_logo.png          256×256（圆角方形底）
 *   entry/src/main/resources/base/media/brand_mark.png          256×256（透明底纯标记，Hero 水印用）
 *   docs/assets/app-icon-preview.png                            1600×940 预览板
 *   docs/assets/app-icon-layered.png                            1024 真实 layered 合成图
 *   docs/assets/ui-icons-preview.png                            UI SVG 图标预览板
 *   （layered_image.json 保持不变；UI 24px SVG 图标由 scripts/icons/gen-ui-icons.mjs 生成，
 *     本脚本结尾会顺带调用它。）
 * 预览板中的 512 主图、各尺寸小图均由刚写出的 background.png + foreground.png
 * 重新读回按 layered 语义真实合成（不是把 foreground 放到白底上）；品牌图标与小尺寸
 * 圆角图标读取同时写出的 brand_logo.png / 真实合成结果，缩放与圆角遮罩仅在展示时施加。
 * 用法：
 *   node scripts/gen-icon.mjs            # 生成全部 PNG + 预览 + SVG
 *   node scripts/gen-icon.mjs --no-svg   # 只生成 PNG 与预览
 *   node scripts/gen-icon.mjs --out <root>  # 写入指定工程根（测试用）
 * ============================================================================
 */
import { deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const outIdx = argv.indexOf('--out');
const OUT_ROOT = outIdx >= 0 && argv[outIdx + 1] ? resolve(argv[outIdx + 1]) : ROOT;

const S = 1024;                 // 设计画布

// ---------- 品牌色 ----------
const C = {
  brand: '#0E6F63',
  brandDeep: '#0A4841',
  brandLight: '#158577',
  inkGreen: '#06332F',
  amber: '#E8A64B',
  amberBright: '#FFD78E',
  amberSoft: '#FFE8BE',
  white: '#FFFFFF'
};

// ---------- 标记几何（设计画布像素，相对画布中心） ----------
const M_LEG_X = 204;            // M 左右柱中心线
const M_TOP_Y = -240;           // M 柱顶中心线
const M_BOTTOM_Y = 102;         // M 左右柱底中心线
const M_VALLEY_Y = 34;          // M 中央谷中心线
const M_STROKE_R = 44;          // 笔画半径（总宽 88）
const DOCK_HALF_W = 224;        // 基座半宽（448）
const DOCK_TOP = 206;           // 基座顶（与 M 底留 60 间隙）
const DOCK_BOTTOM = 278;        // 基座底（高 72）
const DOCK_R = 36;              // 基座圆角

const TILE_RADIUS = 224;        // 独立图标底圆角（1024 设计口径）
const TILE_MARK_SCALE = 1.0;    // 独立图标底内标记的放大系数（保持安全区）
const TILE_RIM_INSET = 7;       // 独立图标底内沿高光的位置
const TILE_RIM_WIDTH = 2.6;     // 内沿高光宽度

// ---------- 基础数学 ----------
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (t) => { const x = clamp01(t); return x * x * (3 - 2 * x); };
const hexRgb = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => v / 255);
};
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** 预乘 alpha 合成：dst 为预乘 RGBA，src 为直通 RGB + alpha */
function over(dst, src, alpha) {
  if (alpha <= 0) return dst;
  const k = dst[3] * (1 - alpha);
  return [
    src[0] * alpha + dst[0] * (1 - alpha),
    src[1] * alpha + dst[1] * (1 - alpha),
    src[2] * alpha + dst[2] * (1 - alpha),
    alpha + k
  ];
}

// ---------- 有向距离场 ----------
function sdSegment(px, py, ax, ay, bx, by) {
  const pax = px - ax, pay = py - ay;
  const bax = bx - ax, bay = by - ay;
  const h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay), 0, 1);
  return Math.hypot(pax - bax * h, pay - bay * h);
}

function sdRoundRect(px, py, cx, cy, hw, hh, r) {
  const qx = Math.abs(px - cx) - hw + r;
  const qy = Math.abs(py - cy) - hh + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}

// ---------- 背景 ----------
const BG_STOPS = [
  [0.00, hexRgb(C.brandLight)],   // 左上亮青绿
  [0.40, hexRgb(C.brand)],        // 主色 jade
  [0.74, hexRgb(C.brandDeep)],    // 深青绿
  [1.00, hexRgb(C.inkGreen)]      // 右下墨绿
];
const BG_GLOW_TOP = hexRgb('#63D7C4');
const BG_GLOW_CENTER = hexRgb('#27A997');
const BG_VIGNETTE = hexRgb('#03211D');
const WHITE = [1, 1, 1];

/** 全幅背景：对角渐变 + 左上柔光 + 中心托底光 + 右下暗角 */
function background(px, py) {
  const t = clamp01((px * 0.56 + py * 0.44) / S);
  let col = BG_STOPS[0][1];
  for (let i = 1; i < BG_STOPS.length; i++) {
    const [pos, c] = BG_STOPS[i];
    if (t <= pos) {
      const [prevPos, prevC] = BG_STOPS[i - 1];
      col = mix(prevC, c, smooth((t - prevPos) / (pos - prevPos)));
      break;
    }
    col = c;
  }
  let out = [col[0], col[1], col[2], 1];

  // 左上柔光（模拟环境光，来自左上）
  const d1 = Math.hypot(px - 300, py - 240);
  out = over(out, BG_GLOW_TOP, 0.17 * smooth(1 - d1 / 640));

  // 中心托底光：让 M 与基座从背景中浮起
  const d2 = Math.hypot(px - 512, py - 520);
  out = over(out, BG_GLOW_CENTER, 0.20 * smooth(1 - d2 / 480));

  // 右下暗角
  const d3 = Math.hypot(px - S, py - S);
  out = over(out, BG_VIGNETTE, 0.46 * smooth(1 - d3 / 840));
  return out;
}

/** layered 背景：全幅背景 + 贴边内高光（系统遮罩会裁出圆角），改善深色桌面上的边缘辨识 */
function backgroundLayered(px, py, ds) {
  let col = background(px, py);
  const inset = Math.min(px, py, S - px, S - py);
  const rimSd = Math.abs(inset - TILE_RIM_INSET) - TILE_RIM_WIDTH / 2;
  const rimCov = smooth(0.5 - rimSd / ds);
  return over(col, WHITE, 0.10 * rimCov);
}

// ---------- 前景标记 ----------
const M_TOP_COLOR = hexRgb('#FFFFFF');
const M_BOTTOM_COLOR = hexRgb('#D3EFE8');
const DOCK_TOP_COLOR = hexRgb('#FFD78E');
const DOCK_BOTTOM_COLOR = hexRgb('#E39B40');

/**
 * 标记采样（返回预乘 RGBA）。坐标以画布中心为原点，scale 为整体缩放。
 * 前景透明：M 与基座之间的间隙、基座之外均为透明；无落影（保持两层同一深度逻辑）。
 */
function markSample(px, py, ds, scale = 1) {
  const x = (px - S / 2) / scale;
  const y = (py - S / 2) / scale;
  let out = [0, 0, 0, 0];

  // 基座：448×72 圆角条，像终端下划线/停靠坞
  const sdDock = sdRoundRect(x, y, 0, (DOCK_TOP + DOCK_BOTTOM) / 2, DOCK_HALF_W,
    (DOCK_BOTTOM - DOCK_TOP) / 2, DOCK_R);
  const dockCov = smooth(0.5 - sdDock / ds);
  if (dockCov > 0) {
    const tDock = smooth(clamp01((y - DOCK_TOP) / (DOCK_BOTTOM - DOCK_TOP)));
    let dockCol = mix(DOCK_TOP_COLOR, DOCK_BOTTOM_COLOR, tDock);
    dockCol = mix(dockCol, WHITE, 0.22 * Math.pow(1 - tDock, 2.2)); // 上沿柔光
    out = over(out, dockCol, dockCov);
  }

  // M：四段圆头折线（左柱、左斜、右斜、右柱）的 SDF 并集
  const s1 = sdSegment(x, y, -M_LEG_X, M_TOP_Y, -M_LEG_X, M_BOTTOM_Y);
  const s2 = sdSegment(x, y, -M_LEG_X, M_TOP_Y, 0, M_VALLEY_Y);
  const s3 = sdSegment(x, y, 0, M_VALLEY_Y, M_LEG_X, M_TOP_Y);
  const s4 = sdSegment(x, y, M_LEG_X, M_TOP_Y, M_LEG_X, M_BOTTOM_Y);
  const sdM = Math.min(Math.min(s1, s2), Math.min(s3, s4)) - M_STROKE_R;
  const mCov = smooth(0.5 - sdM / ds);
  if (mCov > 0) {
    const yTop = M_TOP_Y - M_STROKE_R;
    const yBottom = M_BOTTOM_Y + M_STROKE_R;
    const tM = smooth(clamp01((y - yTop) / (yBottom - yTop)));
    const mCol = mix(M_TOP_COLOR, M_BOTTOM_COLOR, tM);
    out = over(out, mCol, mCov);
  }
  return out;
}

/** 真实 layered 语义的采样：全幅背景 + 透明前景标记（不做圆角裁切，供 layered 合成校验用） */
function sampleLayered(px, py, ds) {
  let col = backgroundLayered(px, py, ds);
  const m = markSample(px, py, ds, 1);
  if (m[3] > 0) {
    const k = 1 - m[3];
    col = [col[0] * k + m[0], col[1] * k + m[1], col[2] * k + m[2], 1];
  }
  return col;
}

// ---------- 采样器（返回预乘 RGBA） ----------
function sampleBackground(px, py) {
  return background(px, py);
}

function sampleBackgroundLayered(px, py, ds) {
  return backgroundLayered(px, py, ds);
}

function sampleForeground(px, py, ds) {
  return markSample(px, py, ds, 1);
}

/** 独立图标底：圆角方形 + 背景 + 内沿高光 + 标记 */
function sampleTile(px, py, ds) {
  const sdTile = sdRoundRect(px, py, S / 2, S / 2, S / 2, S / 2, TILE_RADIUS);
  const tileCov = smooth(0.5 - sdTile / ds);
  if (tileCov <= 0) return [0, 0, 0, 0];
  let col = background(px, py);

  // 内沿高光（沿圆角底边缘内缩的细亮边）
  const inset = -sdTile;
  const rimSd = Math.abs(inset - TILE_RIM_INSET) - TILE_RIM_WIDTH / 2;
  const rimCov = smooth(0.5 - rimSd / ds);
  col = over(col, WHITE, 0.10 * rimCov);

  // 标记（markSample 返回预乘 RGBA，按预乘方式合成到底色上）
  const m = markSample(px, py, ds, TILE_MARK_SCALE);
  if (m[3] > 0) {
    const k = 1 - m[3];
    col = [col[0] * k + m[0], col[1] * k + m[1], col[2] * k + m[2], 1];
  }
  return [col[0] * tileCov, col[1] * tileCov, col[2] * tileCov, col[3] * tileCov];
}

// ---------- 光栅化 ----------
function rasterize(size, sampler, ss = 2) {
  const pixels = Buffer.alloc(size * size * 4);
  const ds = S / (size * ss);
  const per = size * ss;
  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let j = 0; j < ss; j++) {
        for (let i = 0; i < ss; i++) {
          const x = ((px * ss + i + 0.5) / per) * S;
          const y = ((py * ss + j + 0.5) / per) * S;
          const c = sampler(x, y, ds);
          r += c[0]; g += c[1]; b += c[2]; a += c[3];
        }
      }
      const n = ss * ss;
      r /= n; g /= n; b /= n; a /= n;
      const o = (py * size + px) * 4;
      if (a <= 0.0001) {
        pixels[o] = 0; pixels[o + 1] = 0; pixels[o + 2] = 0; pixels[o + 3] = 0;
      } else {
        pixels[o] = Math.round(clamp01(r / a) * 255);
        pixels[o + 1] = Math.round(clamp01(g / a) * 255);
        pixels[o + 2] = Math.round(clamp01(b / a) * 255);
        pixels[o + 3] = Math.round(clamp01(a) * 255);
      }
    }
  }
  return pixels;
}

// ---------- PNG 编码 ----------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([len, body, crc]);
}
function encodePng(width, height, rgba) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;   // bit depth
  ihdr[9] = 6;   // RGBA
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const idat = deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0))
  ]);
}

function writePng(relPath, size, sampler, ss = 2) {
  const file = join(OUT_ROOT, relPath);
  mkdirSync(dirname(file), { recursive: true });
  const t0 = Date.now();
  const png = encodePng(size, size, rasterize(size, sampler, ss));
  writeFileSync(file, png);
  console.log(`[icon] ${relPath}  ${size}x${size}  ${(png.length / 1024).toFixed(1)} KB  ${Date.now() - t0} ms`);
}

// ============================================================================
// layered 真实合成 & 位图缩放（预览用）
// ============================================================================
/** 解码本脚本写出的 8bit RGBA 非隔行 PNG（用于把真实文件重新读回做合成校验） */
function decodePng(buf) {
  let off = 8, w = 0, h = 0, depth = 0, type = 0;
  const idat = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    const kind = buf.toString('ascii', off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    if (kind === 'IHDR') {
      w = data.readUInt32BE(0); h = data.readUInt32BE(4); depth = data[8]; type = data[9];
    } else if (kind === 'IDAT') {
      idat.push(data);
    } else if (kind === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  if (depth !== 8 || type !== 6) throw new Error('decodePng 仅支持 8bit RGBA');
  const raw = inflateSync(Buffer.concat(idat));
  const stride = w * 4;
  const px = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    const rs = y * (stride + 1) + 1;
    for (let x = 0; x < stride; x++) {
      const v = raw[rs + x];
      const a = x >= 4 ? px[y * stride + x - 4] : 0;
      const b = y > 0 ? px[(y - 1) * stride + x] : 0;
      const c = (x >= 4 && y > 0) ? px[(y - 1) * stride + x - 4] : 0;
      let p;
      if (f === 0) p = v;
      else if (f === 1) p = v + a;
      else if (f === 2) p = v + b;
      else if (f === 3) p = v + ((a + b) >> 1);
      else {
        const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
        p = v + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
      }
      px[y * stride + x] = p & 255;
    }
  }
  return { w, h, px };
}

/**
 * 读取刚写出的 entry background.png + foreground.png，按 layered 语义实际合成：
 * 背景不透明铺满，前景按 alpha 叠加。返回 1024×1024 不透明 RGBA。
 */
function buildLayeredComposite() {
  const bg = decodePng(readFileSync(join(OUT_ROOT, 'entry/src/main/resources/base/media/background.png')));
  const fg = decodePng(readFileSync(join(OUT_ROOT, 'entry/src/main/resources/base/media/foreground.png')));
  if (bg.w !== 1024 || fg.w !== 1024) throw new Error('layered 源图尺寸应为 1024');
  const px = Buffer.alloc(1024 * 1024 * 4);
  for (let i = 0; i < 1024 * 1024; i++) {
    const o = i * 4;
    const a = fg.px[o + 3] / 255;
    px[o] = Math.round(fg.px[o] * a + bg.px[o] * (1 - a));
    px[o + 1] = Math.round(fg.px[o + 1] * a + bg.px[o + 1] * (1 - a));
    px[o + 2] = Math.round(fg.px[o + 2] * a + bg.px[o + 2] * (1 - a));
    px[o + 3] = 255;
  }
  // 与“直接采样”结果做一致性抽查（缩到 256 后逐像素比较，避免额外耗时）
  const small = resizeRgba(px, 1024, 1024, 256, 256);
  const direct = rasterize(256, sampleLayered, 3);
  let maxDiff = 0;
  for (let i = 0; i < 256 * 256; i += 7) {
    const o = i * 4;
    maxDiff = Math.max(maxDiff, Math.abs(small[o] - direct[o]), Math.abs(small[o + 1] - direct[o + 1]), Math.abs(small[o + 2] - direct[o + 2]));
  }
  console.log(`[icon] layered 实际合成校验：bg+fg 文件合成与直接采样最大通道差 ${maxDiff}/255（256 尺寸抽样）`);
  return { w: 1024, h: 1024, px };
}

/** 面积平均缩放（预乘 alpha 处理，支持任意整数尺寸；源可为透明底） */
function resizeRgba(src, sw, sh, dw, dh) {
  const out = Buffer.alloc(dw * dh * 4);
  const sx = sw / dw, sy = sh / dh;
  const xw = [];
  for (let x = 0; x < dw; x++) {
    const x0 = x * sx, x1 = (x + 1) * sx, arr = [];
    for (let s = Math.floor(x0); s < Math.min(sw, Math.ceil(x1)); s++) {
      const wgt = Math.min(x1, s + 1) - Math.max(x0, s);
      if (wgt > 0) arr.push([s, wgt / sx]);
    }
    xw.push(arr);
  }
  const yw = [];
  for (let y = 0; y < dh; y++) {
    const y0 = y * sy, y1 = (y + 1) * sy, arr = [];
    for (let s = Math.floor(y0); s < Math.min(sh, Math.ceil(y1)); s++) {
      const wgt = Math.min(y1, s + 1) - Math.max(y0, s);
      if (wgt > 0) arr.push([s, wgt / sy]);
    }
    yw.push(arr);
  }
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (const [syy, wy] of yw[y]) {
        for (const [sxx, wx] of xw[x]) {
          const o = (syy * sw + sxx) * 4;
          const al = (src[o + 3] / 255) * wx * wy;
          r += src[o] * al; g += src[o + 1] * al; b += src[o + 2] * al; a += al;
        }
      }
      const o = (y * dw + x) * 4;
      if (a <= 0.0001) {
        out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0;
      } else {
        out[o] = Math.round(clamp01(r / a / 255) * 255);
        out[o + 1] = Math.round(clamp01(g / a / 255) * 255);
        out[o + 2] = Math.round(clamp01(b / a / 255) * 255);
        out[o + 3] = Math.round(clamp01(a) * 255);
      }
    }
  }
  return out;
}

/** 给位图加圆角遮罩（2×2 超采样），用于在预览中模拟桌面图标遮罩 */
function maskRounded(img, size, radius) {
  const out = Buffer.from(img);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let cov = 0;
      for (let j = 0; j < 2; j++) {
        for (let i = 0; i < 2; i++) {
          const d = sdRoundRect(x + (i + 0.5) / 2, y + (j + 0.5) / 2, size / 2, size / 2, size / 2, size / 2, radius);
          cov += smooth(0.5 - d / 0.55);
        }
      }
      cov /= 4;
      const o = (y * size + x) * 4;
      out[o + 3] = Math.round(out[o + 3] * cov);
    }
  }
  return out;
}

// ============================================================================
// 预览板（1600×960 浅色桌面底）：纯 Node 绘制，含 5×7 点阵标签
// ============================================================================
const FONT = {
  A: ['.###.', '#...#', '#...#', '#####', '#...#', '#...#', '#...#'],
  B: ['####.', '#...#', '#...#', '####.', '#...#', '#...#', '####.'],
  C: ['.###.', '#...#', '#....', '#....', '#....', '#...#', '.###.'],
  D: ['####.', '#...#', '#...#', '#...#', '#...#', '#...#', '####.'],
  E: ['#####', '#....', '#....', '####.', '#....', '#....', '#####'],
  F: ['#####', '#....', '#....', '####.', '#....', '#....', '#....'],
  G: ['.###.', '#...#', '#....', '#.###', '#...#', '#...#', '.###.'],
  H: ['#...#', '#...#', '#...#', '#####', '#...#', '#...#', '#...#'],
  I: ['#####', '..#..', '..#..', '..#..', '..#..', '..#..', '#####'],
  J: ['..###', '...#.', '...#.', '...#.', '...#.', '#..#.', '.##..'],
  K: ['#...#', '#..#.', '#.#..', '##...', '#.#..', '#..#.', '#...#'],
  L: ['#....', '#....', '#....', '#....', '#....', '#....', '#####'],
  M: ['#...#', '##.##', '#.#.#', '#.#.#', '#...#', '#...#', '#...#'],
  N: ['#...#', '##..#', '#.#.#', '#..##', '#...#', '#...#', '#...#'],
  O: ['.###.', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  P: ['####.', '#...#', '#...#', '####.', '#....', '#....', '#....'],
  Q: ['.###.', '#...#', '#...#', '#...#', '#.#.#', '#..#.', '.##.#'],
  R: ['####.', '#...#', '#...#', '####.', '#.#..', '#..#.', '#...#'],
  S: ['.####', '#....', '#....', '.###.', '....#', '....#', '####.'],
  T: ['#####', '..#..', '..#..', '..#..', '..#..', '..#..', '..#..'],
  U: ['#...#', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  V: ['#...#', '#...#', '#...#', '#...#', '#...#', '.#.#.', '..#..'],
  W: ['#...#', '#...#', '#...#', '#.#.#', '#.#.#', '##.##', '#...#'],
  X: ['#...#', '#...#', '.#.#.', '..#..', '.#.#.', '#...#', '#...#'],
  Y: ['#...#', '#...#', '.#.#.', '..#..', '..#..', '..#..', '..#..'],
  Z: ['#####', '....#', '...#.', '..#..', '.#...', '#....', '#####'],
  0: ['.###.', '#...#', '#..##', '#.#.#', '##..#', '#...#', '.###.'],
  1: ['..#..', '.##..', '..#..', '..#..', '..#..', '..#..', '.###.'],
  2: ['.###.', '#...#', '....#', '...#.', '..#..', '.#...', '#####'],
  3: ['####.', '....#', '....#', '.###.', '....#', '....#', '####.'],
  4: ['...#.', '..##.', '.#.#.', '#..#.', '#####', '...#.', '...#.'],
  5: ['#####', '#....', '####.', '....#', '....#', '#...#', '.###.'],
  6: ['..##.', '.#...', '#....', '####.', '#...#', '#...#', '.###.'],
  7: ['#####', '....#', '...#.', '..#..', '.#...', '.#...', '.#...'],
  8: ['.###.', '#...#', '#...#', '.###.', '#...#', '#...#', '.###.'],
  9: ['.###.', '#...#', '#...#', '.####', '....#', '...#.', '.##..'],
  '#': ['.#.#.', '.#.#.', '#####', '.#.#.', '#####', '.#.#.', '.#.#.'],
  '/': ['....#', '....#', '...#.', '..#..', '.#...', '#....', '#....'],
  '+': ['.....', '..#..', '..#..', '#####', '..#..', '..#..', '.....'],
  '%': ['##..#', '##.#.', '...#.', '..#..', '.#...', '.#.##', '#..##'],
  '(': ['...#.', '..#..', '.#...', '.#...', '.#...', '..#..', '...#.'],
  ')': ['.#...', '..#..', '...#.', '...#.', '...#.', '..#..', '.#...'],
  '.': ['.....', '.....', '.....', '.....', '.....', '.##..', '.##..'],
  '-': ['.....', '.....', '.....', '#####', '.....', '.....', '.....'],
  ':': ['.....', '.##..', '.##..', '.....', '.##..', '.##..', '.....'],
  ' ': ['.....', '.....', '.....', '.....', '.....', '.....', '.....']
};

function fillRect(dst, dw, dh, x, y, w, h, rgb) {
  const x0 = Math.max(0, Math.round(x)), y0 = Math.max(0, Math.round(y));
  const x1 = Math.min(dw, Math.round(x + w)), y1 = Math.min(dh, Math.round(y + h));
  for (let yy = y0; yy < y1; yy++) {
    for (let xx = x0; xx < x1; xx++) {
      const o = (yy * dw + xx) * 4;
      dst[o] = rgb[0]; dst[o + 1] = rgb[1]; dst[o + 2] = rgb[2]; dst[o + 3] = 255;
    }
  }
}

/** 在目标上绘制圆角矩形（直通 alpha 合成） */
function drawRoundRect(dst, dw, dh, x, y, w, h, r, rgb, alpha = 1) {
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(dw, Math.ceil(x + w)), y1 = Math.min(dh, Math.ceil(y + h));
  for (let yy = y0; yy < y1; yy++) {
    for (let xx = x0; xx < x1; xx++) {
      const d = sdRoundRect(xx + 0.5, yy + 0.5, x + w / 2, y + h / 2, w / 2, h / 2, r);
      const cov = smooth(0.5 - d / 1.2) * alpha;
      if (cov <= 0) continue;
      const o = (yy * dw + xx) * 4;
      dst[o] = Math.round(rgb[0] * cov + dst[o] * (1 - cov));
      dst[o + 1] = Math.round(rgb[1] * cov + dst[o + 1] * (1 - cov));
      dst[o + 2] = Math.round(rgb[2] * cov + dst[o + 2] * (1 - cov));
      dst[o + 3] = 255;
    }
  }
}

/** 圆角矩形投影：向外羽化的软阴影 */
function drawShadow(dst, dw, dh, x, y, w, h, r, blur, rgb, alpha) {
  const pad = Math.ceil(blur * 2.2);
  const x0 = Math.max(0, Math.floor(x - pad)), y0 = Math.max(0, Math.floor(y - pad));
  const x1 = Math.min(dw, Math.ceil(x + w + pad)), y1 = Math.min(dh, Math.ceil(y + h + pad));
  for (let yy = y0; yy < y1; yy++) {
    for (let xx = x0; xx < x1; xx++) {
      const d = sdRoundRect(xx + 0.5, yy + 0.5, x + w / 2, y + h / 2, w / 2, h / 2, r);
      const a = alpha * (1 - smooth(clamp01(d / (blur * 2.0))));
      if (a <= 0) continue;
      const o = (yy * dw + xx) * 4;
      dst[o] = Math.round(rgb[0] * a + dst[o] * (1 - a));
      dst[o + 1] = Math.round(rgb[1] * a + dst[o + 1] * (1 - a));
      dst[o + 2] = Math.round(rgb[2] * a + dst[o + 2] * (1 - a));
      dst[o + 3] = 255;
    }
  }
}

function textWidth(str, scale) {
  let n = 0;
  for (const ch of str) n += (ch === ' ' ? 4 : 6) * scale;
  return Math.max(0, n - scale);
}

function drawText(dst, dw, dh, str, x, y, scale, rgb, alpha = 1) {
  let cx = x;
  for (const ch of str) {
    const glyph = FONT[ch] || FONT[' '];
    const adv = (ch === ' ' ? 4 : 6) * scale;
    for (let row = 0; row < 7; row++) {
      for (let col = 0; col < 5; col++) {
        if (glyph[row][col] !== '#') continue;
        const px0 = Math.round(cx + col * scale);
        const py0 = Math.round(y + row * scale);
        for (let yy = 0; yy < scale; yy++) {
          for (let xx = 0; xx < scale; xx++) {
            const X = px0 + xx, Y = py0 + yy;
            if (X < 0 || Y < 0 || X >= dw || Y >= dh) continue;
            const o = (Y * dw + X) * 4;
            dst[o] = Math.round(rgb[0] * alpha + dst[o] * (1 - alpha));
            dst[o + 1] = Math.round(rgb[1] * alpha + dst[o + 1] * (1 - alpha));
            dst[o + 2] = Math.round(rgb[2] * alpha + dst[o + 2] * (1 - alpha));
            dst[o + 3] = 255;
          }
        }
      }
    }
    cx += adv;
  }
}

function drawCircleFill(dst, dw, dh, cx, cy, r, rgb, alpha = 1) {
  for (let yy = Math.max(0, Math.floor(cy - r - 1)); yy < Math.min(dh, Math.ceil(cy + r + 1)); yy++) {
    for (let xx = Math.max(0, Math.floor(cx - r - 1)); xx < Math.min(dw, Math.ceil(cx + r + 1)); xx++) {
      const cov = smooth(0.5 - (Math.hypot(xx + 0.5 - cx, yy + 0.5 - cy) - r) / 1.1) * alpha;
      if (cov <= 0) continue;
      const o = (yy * dw + xx) * 4;
      dst[o] = Math.round(rgb[0] * cov + dst[o] * (1 - cov));
      dst[o + 1] = Math.round(rgb[1] * cov + dst[o + 1] * (1 - cov));
      dst[o + 2] = Math.round(rgb[2] * cov + dst[o + 2] * (1 - cov));
      dst[o + 3] = 255;
    }
  }
}

/** 直通 alpha 图像 blit 到不透明画布 */
function blit(dst, dw, dh, src, sw, sh, x0, y0) {
  for (let y = 0; y < sh; y++) {
    const ty = y0 + y;
    if (ty < 0 || ty >= dh) continue;
    for (let x = 0; x < sw; x++) {
      const tx = x0 + x;
      if (tx < 0 || tx >= dw) continue;
      const s = (y * sw + x) * 4;
      const a = src[s + 3] / 255;
      if (a <= 0) continue;
      const d = (ty * dw + tx) * 4;
      dst[d] = Math.round(src[s] * a + dst[d] * (1 - a));
      dst[d + 1] = Math.round(src[s + 1] * a + dst[d + 1] * (1 - a));
      dst[d + 2] = Math.round(src[s + 2] * a + dst[d + 2] * (1 - a));
      dst[d + 3] = 255;
    }
  }
}

const hexToRgb255 = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};

function writePreview() {
  const W = 1600, H = 940;
  const sheet = Buffer.alloc(W * H * 4);
  const cTop = hexToRgb255('#F8FBFA');
  const cBot = hexToRgb255('#E4EEEC');
  // 浅色桌面底：竖向渐变 + 对角柔光 + 细点阵
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const t = y / H;
      let r = cTop[0] + (cBot[0] - cTop[0]) * t;
      let g = cTop[1] + (cBot[1] - cTop[1]) * t;
      let b = cTop[2] + (cBot[2] - cTop[2]) * t;
      // 左上青绿柔光
      const d1 = Math.hypot((x - 160) * 0.8, y - 60) / 900;
      const a1 = 0.10 * smooth(1 - d1);
      r = r * (1 - a1) + 13 * a1; g = g * (1 - a1) + 122 * a1; b = b * (1 - a1) + 108 * a1;
      // 右下琥珀暖光
      const d2 = Math.hypot((x - 1500) * 0.8, y - 920) / 760;
      const a2 = 0.08 * smooth(1 - d2);
      r = r * (1 - a2) + 214 * a2; g = g * (1 - a2) + 138 * a2; b = b * (1 - a2) + 31 * a2;
      // 细点阵（桌面网格，非常克制）
      const gx = x % 40, gy = y % 40;
      const dd = Math.hypot(gx - 20, gy - 20);
      const dotA = 0.055 * smooth(1.5 - dd);
      r = r * (1 - dotA) + 11 * dotA; g = g * (1 - dotA) + 91 * dotA; b = b * (1 - dotA) + 82 * dotA;
      const o = (y * W + x) * 4;
      sheet[o] = Math.round(r); sheet[o + 1] = Math.round(g); sheet[o + 2] = Math.round(b); sheet[o + 3] = 255;
    }
  }

  const ink = hexToRgb255('#0B5B52');
  const body = hexToRgb255('#51635E');
  const muted = hexToRgb255('#82968F');
  const shadowRgb = hexToRgb255('#0E2A26');

  // ---------- 页眉 ----------
  drawText(sheet, W, H, 'MODELDOCK', 88, 54, 4, ink);
  drawText(sheet, W, H, 'LOCAL MODEL DOCK', 88, 96, 2, muted);
  const swatches = [C.brand, C.brandDeep, C.brandLight, C.amber];
  for (let i = 0; i < swatches.length; i++) {
    drawRoundRect(sheet, W, H, 1336 + i * 46, 52, 32, 32, 9, hexToRgb255(swatches[i]), 1);
  }
  const paletteLine = `JADE ${C.brand}   DEEP ${C.brandDeep}   LIGHT ${C.brandLight}   AMBER ${C.amber}`;
  drawText(sheet, W, H, paletteLine, 1512 - textWidth(paletteLine, 2), 96, 2, muted);
  drawRoundRect(sheet, W, H, 88, 132, 1424, 2, 1, ink, 0.13);

  // ---------- 读取真实资源文件 ----------
  const layered = buildLayeredComposite();                               // 1024 真实 bg+fg 合成
  const brandFile = decodePng(readFileSync(join(OUT_ROOT, 'entry/src/main/resources/base/media/brand_logo.png')));
  const bgFile = decodePng(readFileSync(join(OUT_ROOT, 'entry/src/main/resources/base/media/background.png')));
  const fgFile = decodePng(readFileSync(join(OUT_ROOT, 'entry/src/main/resources/base/media/foreground.png')));
  const tileRadius = (size) => size * (TILE_RADIUS / S);
  const layeredAt = (size, rounded) => {
    const img = resizeRgba(layered.px, 1024, 1024, size, size);
    return rounded ? maskRounded(img, size, tileRadius(size)) : img;
  };
  const brandAt = (size) => resizeRgba(brandFile.px, brandFile.w, brandFile.h, size, size);

  // ---------- 左列：512 layered 真实合成（深玉青底 + 白色 M + 琥珀基座） ----------
  const heroSize = 512, heroX = 88, heroY = 174;
  drawShadow(sheet, W, H, heroX - 4, heroY + 16, heroSize + 8, heroSize, 14, 46, shadowRgb, 0.28);
  const heroRounded = maskRounded(layeredAt(heroSize, false), heroSize, tileRadius(heroSize));
  blit(sheet, W, H, heroRounded, heroSize, heroSize, heroX, heroY);
  drawText(sheet, W, H, 'APP ICON / 512 LAYERED + SYSTEM MASK (SIM)', heroX, heroY + heroSize + 24, 2, body);
  drawText(sheet, W, H, 'BACKGROUND.PNG + FOREGROUND.PNG', heroX, heroY + heroSize + 52, 2, muted);
  drawText(sheet, W, H, 'DESIGN SAFE 592/1024 (58%)  M + AMBER DOCK', heroX, heroY + heroSize + 80, 2, muted);
  drawText(sheet, W, H, `JADE ${C.brand}  DEEP ${C.brandDeep}  AMBER ${C.amber}`, heroX, heroY + heroSize + 108, 2, muted);
  // 分层解剖：背景 / 前景（深色卡上展示透明底）/ 合成
  const anatY = 832, anatS = 56, anatX = [88, 196, 304];
  const anatLabels = ['BG', 'FG', 'BG+FG'];
  const bgSmall = maskRounded(resizeRgba(bgFile.px, 1024, 1024, anatS, anatS), anatS, 13);
  const fgSmall = resizeRgba(fgFile.px, 1024, 1024, anatS, anatS);
  const compSmall = maskRounded(resizeRgba(layered.px, 1024, 1024, anatS, anatS), anatS, 13);
  for (let i = 0; i < 3; i++) {
    drawRoundRect(sheet, W, H, anatX[i], anatY, anatS, anatS, 13, hexToRgb255('#0B211E'), 0.92);
  }
  blit(sheet, W, H, bgSmall, anatS, anatS, anatX[0], anatY);
  blit(sheet, W, H, fgSmall, anatS, anatS, anatX[1], anatY);
  blit(sheet, W, H, compSmall, anatS, anatS, anatX[2], anatY);
  for (let i = 0; i < 3; i++) {
    drawText(sheet, W, H, anatLabels[i], anatX[i], anatY + anatS + 8, 2, muted);
  }

  // ---------- 中列：brand_logo 256（真实文件） ----------
  const brandSize = 256, brandX = 700, brandY = 174;
  drawShadow(sheet, W, H, brandX - 4, brandY + 10, brandSize + 8, brandSize, 56, 28, shadowRgb, 0.26);
  blit(sheet, W, H, brandFile.px, brandFile.w, brandFile.h, brandX, brandY);
  drawText(sheet, W, H, 'BRAND LOGO / 256 ROUNDED TILE', brandX, brandY + brandSize + 18, 2, body);

  // brand_logo 小尺寸 96 / 64 / 48 / 32
  drawText(sheet, W, H, 'BRAND LOGO SIZES', brandX, 494, 2, muted);
  let bx = 700;
  for (const sz of [96, 64, 48, 32]) {
    const img = brandAt(sz);
    const by = 520 + (96 - sz) / 2;
    drawShadow(sheet, W, H, bx, by + Math.max(2, sz * 0.04), sz, sz, Math.max(5, sz * 0.22), Math.max(6, sz * 0.16), shadowRgb, 0.20);
    blit(sheet, W, H, img, sz, sz, bx, by);
    const label = String(sz);
    drawText(sheet, W, H, label, bx + (sz - textWidth(label, 2)) / 2, 630, 2, muted);
    bx += sz + 26;
  }

  // 应用图标尺寸（浅色桌面）：128 / 64 / 48 / 32 / 24，真实 layered 合成 + 圆角桌面对齐遮罩
  drawText(sheet, W, H, 'LAYERED COMPOSITE SIZES / LIGHT', brandX, 668, 2, muted);
  const sizesTop = 696;
  let ix = 700;
  for (const sz of [128, 64, 48, 32, 24, 16]) {
    const img = layeredAt(sz, true);
    const yy = sizesTop + (128 - sz) / 2;
    drawShadow(sheet, W, H, ix, yy + Math.max(2, sz * 0.04), sz, sz, tileRadius(sz), Math.max(6, sz * 0.16), shadowRgb, 0.22);
    blit(sheet, W, H, img, sz, sz, ix, yy);
    const label = String(sz);
    drawText(sheet, W, H, label, ix + (sz - textWidth(label, 2)) / 2, sizesTop + 128 + 14, 2, muted);
    ix += sz + 24;
  }

  // ---------- 右列：深色桌面面板 ----------
  const panelX = 1220, panelY = 174, panelW = 292, panelH = 440;
  drawShadow(sheet, W, H, panelX, panelY + 12, panelW, panelH, 28, 34, shadowRgb, 0.30);
  drawRoundRect(sheet, W, H, panelX, panelY, panelW, panelH, 28, hexToRgb255('#0B211E'), 1);
  for (let y = 0; y < panelH; y++) {
    const a = 0.07 * smooth(1 - y / panelH);
    for (let x = 0; x < panelW; x++) {
      const px = panelX + x, py = panelY + y;
      const d = sdRoundRect(px + 0.5, py + 0.5, panelX + panelW / 2, panelY + panelH / 2, panelW / 2, panelH / 2, 28);
      if (d > 0) continue;
      const o = (py * W + px) * 4;
      sheet[o] = Math.round(255 * a + sheet[o] * (1 - a));
      sheet[o + 1] = Math.round(255 * a + sheet[o + 1] * (1 - a));
      sheet[o + 2] = Math.round(255 * a + sheet[o + 2] * (1 - a));
    }
  }
  drawText(sheet, W, H, 'DARK SURFACE', panelX + 24, panelY + 24, 2, hexToRgb255('#9FC5BE'));

  // 深色桌面：128 合成图标
  const d128 = layeredAt(128, true);
  blit(sheet, W, H, d128, 128, 128, panelX + (panelW - 128) / 2, panelY + 58);
  drawText(sheet, W, H, '128', panelX + (panelW - textWidth('128', 2)) / 2, panelY + 194, 2, hexToRgb255('#7FA39C'));

  // 品牌 logo 64
  const dBrand = brandAt(64);
  blit(sheet, W, H, dBrand, 64, 64, panelX + (panelW - 64) / 2, panelY + 226);

  // 深色桌面：64 / 48 / 32 / 24 合成图标
  const rowX = [panelX + 24, panelX + 112, panelX + 184, panelX + 236];
  const rowSizes = [64, 48, 32, 24];
  for (let i = 0; i < rowSizes.length; i++) {
    const sz = rowSizes[i];
    const img = layeredAt(sz, true);
    blit(sheet, W, H, img, sz, sz, rowX[i], panelY + 316 + (64 - sz) / 2);
    const label = String(sz);
    drawText(sheet, W, H, label, rowX[i] + (sz - textWidth(label, 2)) / 2, panelY + 394, 2, hexToRgb255('#7FA39C'));
  }

  // 面板下方说明
  drawText(sheet, W, H, 'MARK / M + LOCAL DOCK', panelX, panelY + panelH + 24, 2, body);
  drawText(sheet, W, H, 'ACCENT / AMBER DOCK', panelX, panelY + panelH + 52, 2, body);
  drawText(sheet, W, H, 'STROKE 88 / DOCK 448X72 R36', panelX, panelY + panelH + 80, 2, muted);
  drawText(sheet, W, H, 'GAP 60 / DESIGN SAFE 592', panelX, panelY + panelH + 108, 2, muted);
  drawText(sheet, W, H, 'NO SHADOW / EDGE RIM 10%', panelX, panelY + panelH + 136, 2, muted);

  const file = join(OUT_ROOT, 'docs/assets/app-icon-preview.png');
  mkdirSync(dirname(file), { recursive: true });
  const png = encodePng(W, H, sheet);
  writeFileSync(file, png);
  console.log(`[icon] docs/assets/app-icon-preview.png  ${W}x${H}  ${(png.length / 1024).toFixed(1)} KB`);
  return layered;
}

// ---------- 执行 ----------
writePng('AppScope/resources/base/media/background.png', 1024, sampleBackgroundLayered, 2);
writePng('AppScope/resources/base/media/foreground.png', 1024, sampleForeground, 2);
writePng('entry/src/main/resources/base/media/background.png', 1024, sampleBackgroundLayered, 2);
writePng('entry/src/main/resources/base/media/foreground.png', 1024, sampleForeground, 2);
writePng('entry/src/main/resources/base/media/startIcon.png', 512, sampleTile, 3);
writePng('entry/src/main/resources/base/media/brand_logo.png', 256, sampleTile, 4);
writePng('entry/src/main/resources/base/media/brand_mark.png', 256, sampleForeground, 4);

// 预览板：读取真实 layered 文件做 bg+fg 合成，并输出合成大图作为证据
const layeredImage = writePreview();
{
  const file = join(OUT_ROOT, 'docs/assets/app-icon-layered.png');
  mkdirSync(dirname(file), { recursive: true });
  const png = encodePng(1024, 1024, layeredImage.px);
  writeFileSync(file, png);
  console.log(`[icon] docs/assets/app-icon-layered.png  1024x1024  ${(png.length / 1024).toFixed(1)} KB`);
}

if (!argv.includes('--no-svg')) {
  try {
    const { generateUiIcons } = await import('./icons/gen-ui-icons.mjs');
    await generateUiIcons({ root: OUT_ROOT });
  } catch (err) {
    console.error('[icon] UI SVG 图标生成失败（可用 --no-svg 跳过）：', err.message);
    process.exitCode = 1;
  }
}
