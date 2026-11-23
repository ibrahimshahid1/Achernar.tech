#!/usr/bin/env node
/**
 * Style bans for the redesigned frontend (redesign plan 1.3 and 3.12; a CI
 * gate from M2).
 *
 *   node scripts/check-style-bans.mjs            scan src/
 *   node scripts/check-style-bans.mjs FILE ...   scan only these files
 *   node scripts/check-style-bans.mjs --rules    list the rules
 *
 * Code files (.ts, .tsx, .js, .jsx, .mjs) are parsed with TypeScript. Class
 * rules look at every string and template literal (comments and JSX text are
 * not scanned), so they cover className, cn(), cva() and class constants
 * alike. DOM rules (title=, popover, showModal, requestFullscreen) look at
 * the syntax tree. CSS files are checked for the same bans written as
 * properties, and @apply lines go through the class rules.
 *
 * Plan 8.4 rule 5 is checked in both directions: new code may not use a
 * class the legacy stylesheets define (legacy-class), and legacy files, which
 * are otherwise exempt, may not use Tailwind utilities (legacy-utility).
 * Whether a token is a utility is decided by Tailwind's own design system,
 * loaded from src/styles/index.css, so theme tokens and custom variants count.
 *
 * Exceptions live in scripts/style-bans.allowlist.json. Each names the file,
 * the rule, the exact pattern and the reason; an entry that no longer matches
 * anything fails the run, so the list cannot rot. Exits 1 on any violation.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const FRONTEND = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SCAN_ROOT = "src";
const ALLOWLIST_FILE = "scripts/style-bans.allowlist.json";
const CODE_EXT = /\.(?:[cm]?[jt]sx?)$/;
const CSS_EXT = /\.css$/;
const LEGACY_CSS_DIR = "src/styles/legacy";
const STYLES_ENTRY = "src/styles/index.css";

/*
 * Not scanned for the visual bans until M7, only for Tailwind utilities
 * (legacy-utility). The legacy console stays reachable at /legacy and is
 * deleted with its CSS in M7 (plan 8.4 rule 7, 8.5); before that it is not
 * restyled (plan 8.1 rule 5, 8.6), and /legacy is excluded from every UI gate.
 * Remove entries as files are deleted; a path that no longer exists is
 * reported as a note.
 */
const LEGACY_EXEMPT = {
  reason:
    "Legacy console (plan 8.4): reachable at /legacy until M7, deleted then, and not restyled before. Excluded from the style bans like every other UI gate.",
  paths: [
    { path: "src/styles/legacy/", until: "M7" },
    { path: "src/pages/Dashboard.tsx", until: "M7" },
    { path: "src/pages/RunRoom.tsx", until: "M7" },
    { path: "src/components/TopNav.tsx", until: "M4" },
    { path: "src/components/HardwareConsole.tsx", until: "M7" },
    { path: "src/components/HardwareDeviceSelector.tsx", until: "M7" },
    { path: "src/components/EquipmentCard.tsx", until: "M7" },
    { path: "src/components/EquipmentEventLog.tsx", until: "M7" },
    { path: "src/components/MjpegLiveView.tsx", until: "M7" },
    { path: "src/components/CameraControls.tsx", until: "M7" },
    { path: "src/components/CloudValidationPanel.tsx", until: "M7" },
    { path: "src/components/CocCaptureContextForm.tsx", until: "M7" },
    { path: "src/components/CocCoverageSummary.tsx", until: "M7" },
    { path: "src/components/filter/index.tsx", until: "M7" },
    { path: "src/components/focus/index.tsx", until: "M9" },
    { path: "src/components/focuser/index.tsx", until: "M7" },
    { path: "src/components/guider/index.tsx", until: "M7" },
    { path: "src/components/mount/index.tsx", until: "M7" },
    { path: "src/components/safety/index.tsx", until: "M7" },
    { path: "src/components/weather/index.tsx", until: "M7" },
  ],
};

const TEST_EXEMPT = {
  pattern: /\.(?:test|spec)\.[cm]?[jt]sx?$/,
  reason:
    "Tests are not shipped UI and may hold banned strings as fixtures or assertions. The rendered app is covered by the focus and night purity checks (plan 9.3, 9.4).",
};

const RULES = {
  radius:
    "Radius above 4 px, or rounded-full. Use rounded-none (panes, tables, wells), rounded-sm/md (2 px controls, chips) or rounded-lg (4 px popovers, menus, dialogs).",
  gradient: "Decorative gradient. Use flat token fills; a gradient that encodes data (colourbar, heat map) needs an allowlist entry.",
  shadow: "Shadow or glow. The only shadow is shadow-overlay, on floating layers, with border border-border-strong.",
  blur: "Blur or backdrop filter. Use opaque surfaces.",
  animation: 'Spinner, pulse or decorative animation. Show a static "Working… 00:12" timer and a lifecycle chip.',
  "transform-motion":
    "Transform motion (zoom, slide, spin, transition-transform, or a translate/scale/rotate/skew that depends on state). Use opacity fades of 120 ms or less, or position with layout properties.",
  duration: "Transition or animation longer than 160 ms. Fades are 120 ms or less; panel collapse is 160 ms.",
  "disabled-opacity": "Opacity used for a disabled state. Use text-fg-disabled and token borders, so contrast stays measurable.",
  "outline-none":
    "Focus outline removed. Keep the 2 px ring outline: focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring.",
  "ring-halo": "Ring focus halo or focus border change. Focus is the 2 px solid ring outline only.",
  "hard-coded-colour": "Hard-coded colour. Use the tokens (bg-surface-2, text-fg, border-border-strong, text-status-*, ...).",
  "text-size":
    "Text outside the type scale (11 to 20 px). Use text-micro … text-xl, text-readout / text-readout-lg, or text-(length:--control-text).",
  "title-attribute": "title= draws an OS tooltip, which leaks light in Night. Put the text on screen; a Radix Tooltip may repeat it.",
  "show-modal": "<dialog>.showModal() renders in the top layer, above the Night guard. Use the Radix Dialog.",
  "popover-attribute": "The popover attribute renders in the top layer, above the Night guard. Use the Radix Popover.",
  fullscreen: "requestFullscreen() on an element lifts it above the Night guard. Call it only on document.documentElement.",
  skeleton: "Skeleton and spinner primitives are banned (plan 1.3, 7.1). Show a static state instead.",
  "legacy-class":
    "Class defined by the legacy stylesheets (src/styles/legacy/), used in new code (plan 8.4 rule 5). Build with tokens and utilities; the legacy classes are deleted in M7.",
  "legacy-utility":
    "Tailwind utility in a legacy file (plan 8.4 rule 5). Legacy files are not utility sources, so the class does nothing there or changes when other code generates it. Restyle in the redesigned component instead.",
};

// ── class tokens ────────────────────────────────────────────────────────────

/** Splits "group-hover:md:-translate-x-1!" into variants and its base utility. */
function parseToken(token) {
  const parts = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < token.length; i++) {
    const c = token[i];
    if (c === "[" || c === "(") depth++;
    else if (c === "]" || c === ")") depth = Math.max(0, depth - 1);
    else if (c === ":" && depth === 0) {
      parts.push(token.slice(start, i));
      start = i + 1;
    }
  }
  let base = token.slice(start).replace(/^!/, "").replace(/!$/, "");
  const negative = base.startsWith("-");
  if (negative) base = base.slice(1);
  return { variants: parts, base };
}

// Variants that never change with interaction or state: media, theme,
// direction and structural (pseudo-element and child) variants. A transform
// under any other variant (hover, data-*, aria-*, group-*, has-*, an
// arbitrary selector) switches between states, which is transform motion.
const STATIC_VARIANT =
  /^(?:sm|md|lg|xl|2xl|max-(?:sm|md|lg|xl|2xl)|min-\[.*\]|max-\[.*\]|@.*|ltr|rtl|dark|night|daylight|print|portrait|landscape|motion-safe|motion-reduce|contrast-more|contrast-less|forced-colors|not-forced-colors|inverted-colors|pointer-(?:fine|coarse|none)|any-pointer-(?:fine|coarse|none)|supports-.*|noscript|\*|\*\*|before|after|placeholder|file|marker|selection|first-line|first-letter|backdrop|first|last|only|odd|even|first-of-type|last-of-type|only-of-type|nth-.*|empty)$/;

const COLOUR_PREFIX =
  "(?:bg|text|border(?:-[xytrblse])?|ring|ring-offset|outline|fill|stroke|divide|decoration|accent|caret|placeholder|shadow|inset-shadow|drop-shadow|from|via|to)";
const WHITE_BLACK = new RegExp(`^${COLOUR_PREFIX}-(?:white|black)(?:/.+)?$`);
const PALETTE = new RegExp(
  `^${COLOUR_PREFIX}-(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose|mauve|olive|mist|taupe)-(?:50|[1-9]00|950)(?:/.+)?$`,
);
const ARBITRARY_COLOUR = /-\[(?:#[0-9a-fA-F]{3,8}|(?:rgba?|hsla?|oklch|oklab|lab|lch|hwb|color)\()/;
const ALLOWED_SHADOW = new Set(["shadow-overlay", "shadow-none", "inset-shadow-none", "drop-shadow-none", "text-shadow-none"]);

/** A length in px, or null when it is not a plain px/rem length. */
function toPx(value) {
  const m = /^(\d*\.?\d+)(px|rem)$/.exec(value.trim());
  if (!m) return null;
  return m[2] === "rem" ? Number(m[1]) * 16 : Number(m[1]);
}

function radiusValueOk(value) {
  const v = value.trim();
  if (/^(?:0|0px|none|inherit|initial)$/.test(v)) return true;
  if (/^var\(--radius-(?:xs|sm|md|lg|xl|2xl|3xl|4xl)\)$/.test(v) || /^--radius-(?:xs|sm|md|lg|xl|2xl|3xl|4xl)$/.test(v)) return true;
  const px = toPx(v);
  return px !== null && px <= 4;
}

function durationMs(value) {
  const m = /^(\d*\.?\d+)(ms|s)$/.exec(value.trim());
  if (!m) return null;
  return m[2] === "s" ? Number(m[1]) * 1000 : Number(m[1]);
}

/** Rule hits for one class token: [{ rule }]. */
function checkClassToken(token) {
  const { variants, base } = parseToken(token);
  const hits = [];
  const hit = (rule) => hits.push({ rule });

  // Arbitrary properties: [prop:value]
  const prop = /^\[([a-z-]+):(.+)\]$/.exec(base);
  if (prop) {
    const [, name, raw] = prop;
    const value = raw.replace(/_/g, " ");
    if (name.endsWith("radius") && !radiusValueOk(value)) hit("radius");
    if (/gradient\(/.test(value)) hit("gradient");
    if (/(?:^|-)shadow$/.test(name) && !/^none$/.test(value.trim())) hit("shadow");
    if (/filter$/.test(name) && /blur\(|drop-shadow\(/.test(value)) hit(/blur\(/.test(value) ? "blur" : "shadow");
    if (name === "animation" || name === "animation-name") if (!/^none\b/.test(value.trim())) hit("animation");
    if (/^(?:outline|outline-style|outline-width)$/.test(name) && /^(?:none|0)\b/.test(value.trim())) hit("outline-none");
    if (name === "font-size") {
      const px = toPx(value);
      if (px === null || px < 11 || px > 20) hit("text-size");
    }
    if (/^(?:color|background|background-color|border-color|fill|stroke)$/.test(name) && /#[0-9a-fA-F]{3,8}\b|(?:rgba?|hsla?|oklch|oklab|hwb)\(/.test(value)) {
      hit("hard-coded-colour");
    }
    if (/^(?:translate|scale|rotate|transform)$/.test(name) && variants.some((v) => !STATIC_VARIANT.test(v))) hit("transform-motion");
    return hits;
  }

  const radius = /^rounded(?:-(?:s|e|t|r|b|l|ss|se|es|ee|tl|tr|br|bl))?(?:-(.+))?$/.exec(base);
  if (radius) {
    const v = radius[1];
    if (v === "full") hit("radius");
    else if (v && /^[[(]/.test(v) && !radiusValueOk(v.slice(1, -1))) hit("radius");
  }

  if (/^(?:bg-gradient-|bg-linear-|bg-radial|bg-conic|from-|via-|to-)/.test(base) || /gradient\(/.test(base)) hit("gradient");

  if (/^(?:shadow|inset-shadow|drop-shadow|text-shadow)(?:-|$)/.test(base) && !ALLOWED_SHADOW.has(base)) hit("shadow");

  if (/^(?:blur|backdrop)(?:-|$)/.test(base) || /blur\(/.test(base)) hit("blur");

  if (/^animate-(?:spin|pulse|bounce|ping)$/.test(base) || /^animate-[[(]/.test(base)) hit("animation");

  if (/^(?:zoom-(?:in|out)|slide-(?:in|out)|spin-(?:in|out))(?:-|$)/.test(base) || base === "transition-transform") {
    hit("transform-motion");
  } else if (/^(?:translate|scale|rotate|skew)(?:-|$)/.test(base) && variants.some((v) => !STATIC_VARIANT.test(v))) {
    hit("transform-motion");
  }

  const duration = /^duration-(?:(\d+)|\[(.+)\])$/.exec(base);
  if (duration) {
    const ms = duration[1] !== undefined ? Number(duration[1]) : durationMs(duration[2]);
    if (ms !== null && ms > 160) hit("duration");
  }

  if (/^opacity-/.test(base) && variants.some((v) => /disabled/.test(v))) hit("disabled-opacity");

  if (base === "outline-none" || base === "outline-hidden" || base === "outline-0") hit("outline-none");

  const focusVariant = variants.some((v) => /focus/.test(v));
  if (base.startsWith("ring-ring/")) hit("ring-halo");
  else if (focusVariant && /^ring(?:-|$)/.test(base) && base !== "ring-0" && base !== "ring-offset-0") hit("ring-halo");
  else if (focusVariant && base === "border-ring") hit("ring-halo");

  if (WHITE_BLACK.test(base) || PALETTE.test(base) || ARBITRARY_COLOUR.test(base)) hit("hard-coded-colour");

  if (/^text-[2-9]xl(?:\/.+)?$/.test(base)) hit("text-size");
  const arbitraryText = /^text-\[([^\]]+)\](?:\/.+)?$/.exec(base);
  if (arbitraryText && !arbitraryText[1].startsWith("length:")) {
    const inner = arbitraryText[1];
    const px = toPx(inner);
    if (px !== null ? px < 11 || px > 20 : /^\d|clamp\(|calc\(|min\(|max\(|\d(?:em|vw|vh|vmin|vmax)\b/.test(inner)) hit("text-size");
  }

  return hits;
}

// ── code files ──────────────────────────────────────────────────────────────

const HEX_COLOUR = /(?<![\w&#])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})(?![\w-])/g;
const FUNCTIONAL_COLOUR = /\b(?:rgba?|hsla?|oklch|oklab|hwb)\(\s*[\d.]/g;
const PASS_THROUGH_MODULE = /(?:^radix-ui$|^@radix-ui\/|^cmdk$|^vaul$|^react-resizable-panels$|components\/ui\/)/;
// Components that render their title prop as visible text, not a DOM title.
const TITLE_CONSUMERS = new Set(["CommandDialog"]);
const FULLSCREEN_METHODS = new Set(["requestFullscreen", "webkitRequestFullscreen", "webkitRequestFullScreen", "mozRequestFullScreen", "msRequestFullscreen"]);
const ROOT_RECEIVERS = new Set(["document.documentElement", "window.document.documentElement", "globalThis.document.documentElement"]);
const POPOVER_ATTRIBUTES = new Set(["popover", "popoverTarget", "popovertarget", "popoverTargetAction", "popovertargetaction"]);

/**
 * ctx.legacy: a legacy file, checked only for Tailwind utilities.
 * ctx.legacyClasses: class names the legacy stylesheets define.
 * ctx.isUtility(token): whether Tailwind generates CSS for the token.
 */
function scanCode(rel, text, ctx) {
  const kind = /\.[cm]?tsx$|\.jsx$/.test(rel) ? ts.ScriptKind.TSX : /\.[cm]?ts$/.test(rel) ? ts.ScriptKind.TS : ts.ScriptKind.JS;
  const isJsx = kind === ts.ScriptKind.TSX || rel.endsWith(".jsx");
  const sf = ts.createSourceFile(rel, text, ts.ScriptTarget.Latest, true, kind);
  const found = [];
  const report = (pos, rule, match, siblings = []) => {
    const { line, character } = sf.getLineAndCharacterOfPosition(pos);
    found.push({ file: rel, line: line + 1, column: character + 1, rule, match, siblings });
  };

  // Which JSX tags pass their props to a DOM element.
  const importedFrom = new Map();
  for (const statement of sf.statements) {
    if (!ts.isImportDeclaration(statement) || !ts.isStringLiteral(statement.moduleSpecifier)) continue;
    const from = statement.moduleSpecifier.text;
    const clause = statement.importClause;
    if (!clause) continue;
    if (clause.name) importedFrom.set(clause.name.text, from);
    const bindings = clause.namedBindings;
    if (bindings && ts.isNamespaceImport(bindings)) importedFrom.set(bindings.name.text, from);
    if (bindings && ts.isNamedImports(bindings)) for (const el of bindings.elements) importedFrom.set(el.name.text, from);
  }
  const inUiDir = rel.startsWith("src/components/ui/");
  const passesTitleToDom = (tagName) => {
    const tag = tagName.getText(sf);
    if (/^[a-z]/.test(tag) || tag.includes("-")) return true;
    const root = tag.split(".")[0];
    if (TITLE_CONSUMERS.has(root)) return false;
    const from = importedFrom.get(root);
    if (from === undefined) return false;
    return PASS_THROUGH_MODULE.test(from) || (inUiDir && from.startsWith("./"));
  };

  // A literal is certainly a class list under className, inside cn()/cva()/
  // clsx(), or assigned to a name ending in class/classes/className or
  // variant(s), such as "fooClasses" or "buttonVariants". Anchored at the end
  // so "classify", "classification" or "CLASS_TEXT" are not class lists.
  // Elsewhere a bare word such as "shadow" or "blur" is prose or an event
  // name, so only tokens shaped like utilities (with "-", ":" or "[") count.
  const inClassContext = (node) => {
    for (let n = node.parent; n && !ts.isSourceFile(n); n = n.parent) {
      if (ts.isJsxAttribute(n)) return /^(?:className|class)$/.test(n.name.getText(sf));
      if (ts.isCallExpression(n)) {
        const callee = n.expression.getText(sf);
        if (/^(?:cn|cva|cx|clsx|classNames|twMerge|twJoin)$/.test(callee)) return true;
      }
      if ((ts.isVariableDeclaration(n) || ts.isPropertyAssignment(n) || ts.isPropertyDeclaration(n)) && n.name && /(?:class(?:es|names?)?|variants?)$/i.test(n.name.getText(sf))) {
        return true;
      }
      if (ts.isBlock(n) || ts.isSourceFile(n)) return false;
    }
    return false;
  };

  const scanLiteral = (node) => {
    const start = node.getStart(sf);
    const raw = text.slice(start, node.getEnd());
    // Strip the delimiters: quotes, backticks, "${" and "}" around template parts.
    const open = /^(?:["'`]|\})/.exec(raw)?.[0].length ?? 0;
    const close = /(?:["'`]|\$\{)$/.exec(raw)?.[0].length ?? 0;
    const body = raw.slice(open, raw.length - close);
    const tokens = [...body.matchAll(/\S+/g)];
    const siblings = tokens.map((m) => m[0]);
    const classContext = inClassContext(node);
    if (ctx.legacy) {
      // A legacy class that is also a utility name (grow) is legacy usage.
      if (!classContext) return;
      for (const m of tokens) {
        if (!ctx.legacyClasses.has(m[0]) && ctx.isUtility(m[0])) report(start + open + m.index, "legacy-utility", m[0], siblings);
      }
      return;
    }
    for (const m of tokens) {
      if (!classContext && /^[a-z]+$/.test(m[0])) continue;
      for (const { rule } of checkClassToken(m[0])) report(start + open + m.index, rule, m[0], siblings);
      if (classContext && ctx.legacyClasses.has(m[0]) && !ctx.isUtility(m[0])) report(start + open + m.index, "legacy-class", m[0], siblings);
    }
    if (isJsx) {
      for (const m of body.matchAll(HEX_COLOUR)) report(start + open + m.index, "hard-coded-colour", m[0], siblings);
      for (const m of body.matchAll(FUNCTIONAL_COLOUR)) report(start + open + m.index, "hard-coded-colour", m[0], siblings);
    }
  };

  const isSkippedLiteral = (node) => {
    const parent = node.parent;
    if (!parent) return false;
    if ((ts.isImportDeclaration(parent) || ts.isExportDeclaration(parent)) && parent.moduleSpecifier === node) return true;
    if (ts.isExternalModuleReference(parent)) return true;
    if (ts.isLiteralTypeNode(parent)) return true;
    if (ts.isPropertyAssignment(parent) && parent.name === node) return true;
    if (ts.isCallExpression(parent) && (parent.expression.kind === ts.SyntaxKind.ImportKeyword || parent.expression.getText(sf) === "require")) return true;
    return false;
  };

  const visit = (node) => {
    if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node) || ts.isTemplateHead(node) || ts.isTemplateMiddle(node) || ts.isTemplateTail(node)) {
      if (!isSkippedLiteral(node)) scanLiteral(node);
    }

    if (ctx.legacy) {
      node.forEachChild(visit);
      return;
    }

    if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier) && /(?:^|\/)(?:skeleton|spinner)$/.test(node.moduleSpecifier.text)) {
      report(node.moduleSpecifier.getStart(sf), "skeleton", node.moduleSpecifier.text);
    }

    if (ts.isJsxAttribute(node)) {
      const name = node.name.getText(sf);
      const element = node.parent.parent;
      if (name === "title" && passesTitleToDom(element.tagName)) report(node.getStart(sf), "title-attribute", "title=");
      if (POPOVER_ATTRIBUTES.has(name)) report(node.getStart(sf), "popover-attribute", `${name}=`);
    }

    if (ts.isPropertyAccessExpression(node)) {
      const name = node.name.text;
      if (name === "showModal") report(node.name.getStart(sf), "show-modal", "showModal");
      if (name === "showPopover" || name === "togglePopover") report(node.name.getStart(sf), "popover-attribute", name);
      if (FULLSCREEN_METHODS.has(name)) {
        const receiver = node.expression.getText(sf).replace(/\s+/g, "").replace(/\?\./g, ".");
        if (!ROOT_RECEIVERS.has(receiver)) report(node.name.getStart(sf), "fullscreen", `${receiver}.${name}`);
      }
    }

    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression) && node.expression.name.text === "setAttribute") {
      const first = node.arguments[0];
      if (first && ts.isStringLiteralLike(first)) {
        if (first.text === "title") report(node.getStart(sf), "title-attribute", 'setAttribute("title")');
        if (POPOVER_ATTRIBUTES.has(first.text)) report(node.getStart(sf), "popover-attribute", `setAttribute("${first.text}")`);
      }
    }

    node.forEachChild(visit);
  };
  visit(sf);
  return found;
}

// ── CSS files ───────────────────────────────────────────────────────────────

function scanCss(rel, source) {
  // Blank out comments, keeping offsets and newlines.
  const text = source.replace(/\/\*[\s\S]*?\*\//g, (c) => c.replace(/[^\n]/g, " "));
  const found = [];
  const lineStarts = [0];
  for (let i = 0; i < text.length; i++) if (text[i] === "\n") lineStarts.push(i + 1);
  const report = (index, rule, match) => {
    let lo = 0;
    let hi = lineStarts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (lineStarts[mid] <= index) lo = mid;
      else hi = mid - 1;
    }
    found.push({ file: rel, line: lo + 1, column: index - lineStarts[lo] + 1, rule, match: match.trim(), siblings: [] });
  };
  const declarations = (property) => text.matchAll(new RegExp(`(?<![-\\w])(${property})\\s*:\\s*([^;{}]+)`, "g"));

  for (const m of text.matchAll(/(?:repeating-)?(?:linear|radial|conic)-gradient\(/g)) report(m.index, "gradient", m[0]);
  for (const m of text.matchAll(/(?<![-\w])backdrop-filter\s*:|\bblur\(/g)) report(m.index, "blur", m[0]);
  for (const m of text.matchAll(/\bdrop-shadow\(/g)) report(m.index, "shadow", m[0]);
  for (const m of text.matchAll(/@keyframes\s+[\w-]+/g)) report(m.index, "animation", m[0]);

  for (const m of declarations("border(?:-[a-z]+)*-radius")) {
    const lengths = m[2].replace(/!important/, "").trim().split(/[\s/]+/).filter(Boolean);
    if (lengths.some((v) => !radiusValueOk(v))) report(m.index, "radius", m[0]);
  }
  for (const m of declarations("box-shadow|text-shadow")) {
    const value = m[2].replace(/!important/, "").trim();
    if (!/^(?:none|var\(--(?:ac-)?shadow-overlay\))$/.test(value)) report(m.index, "shadow", m[0]);
  }
  for (const m of declarations("outline|outline-style|outline-width")) {
    if (/^(?:none|0)(?:px)?\b/.test(m[2].trim())) report(m.index, "outline-none", m[0]);
  }
  for (const m of declarations("animation|animation-name")) {
    if (!/^none\b/.test(m[2].trim())) report(m.index, "animation", m[0]);
  }
  for (const m of declarations("transition|transition-property")) {
    if (/\b(?:transform|translate|scale|rotate)\b/.test(m[2])) report(m.index, "transform-motion", m[0]);
  }
  for (const m of declarations("transition|transition-duration|animation-duration")) {
    const times = [...m[2].matchAll(/(\d*\.?\d+)(ms|s)\b/g)].map((t) => durationMs(t[0]));
    if (times.some((ms) => ms > 160)) report(m.index, "duration", m[0]);
  }
  for (const m of declarations("font-size")) {
    const px = toPx(m[2].replace(/!important/, ""));
    if (px !== null && (px < 11 || px > 20)) report(m.index, "text-size", m[0]);
  }
  for (const m of text.matchAll(/@apply\s+([^;]+);/g)) {
    const listStart = m.index + m[0].indexOf(m[1]);
    for (const t of m[1].matchAll(/\S+/g)) {
      for (const { rule } of checkClassToken(t[0])) report(listStart + t.index, rule, t[0]);
    }
  }
  return found;
}

// ── driver ──────────────────────────────────────────────────────────────────

const toRel = (absolute) => path.relative(FRONTEND, absolute).split(path.sep).join("/");
const legacyEntry = (rel) => LEGACY_EXEMPT.paths.find((e) => (e.path.endsWith("/") ? rel.startsWith(e.path) : rel === e.path));

function walk(dir, out) {
  for (const name of readdirSync(dir)) {
    const absolute = path.join(dir, name);
    if (statSync(absolute).isDirectory()) walk(absolute, out);
    else if (CODE_EXT.test(name) || CSS_EXT.test(name)) out.push(absolute);
  }
  return out;
}

/** Every class name a selector in the legacy stylesheets mentions. */
function loadLegacyClasses() {
  const dir = path.join(FRONTEND, LEGACY_CSS_DIR);
  const names = new Set();
  if (!existsSync(dir)) return names;
  for (const name of readdirSync(dir)) {
    if (!CSS_EXT.test(name)) continue;
    const css = readFileSync(path.join(dir, name), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
    for (const block of css.matchAll(/([^{}]+)\{/g)) {
      for (const m of block[1].matchAll(/\.(-?[_a-zA-Z][\w-]*)/g)) names.add(m[1]);
    }
  }
  return names;
}

/** Tailwind's design system for the app's stylesheet, so theme tokens and custom variants resolve. */
async function loadUtilityCheck() {
  const require = createRequire(path.join(FRONTEND, "package.json"));
  const { __unstable__loadDesignSystem } = require("tailwindcss");
  // Resolve "pkg" and "pkg/sub.css" through the package's style export, as Vite does.
  const packageCss = (id) => {
    const m = /^(@[^/]+\/[^/]+|[^/]+)(\/.*)?$/.exec(id);
    // Not require.resolve("pkg/package.json"): packages with an exports map may not export it.
    const dir = require.resolve.paths(m[1]).map((p) => path.join(p, m[1])).find((d) => existsSync(path.join(d, "package.json")));
    if (!dir) throw new Error(`cannot find the package for stylesheet "${id}"`);
    const pkg = JSON.parse(readFileSync(path.join(dir, "package.json"), "utf8"));
    const sub = m[2] ? `.${m[2]}` : ".";
    const target = pkg.exports?.[sub];
    const file = typeof target === "string" ? target : (target?.style ?? target?.default ?? (sub === "." ? (pkg.style ?? "index.css") : sub));
    return path.resolve(dir, file);
  };
  const loadStylesheet = async (id, base) => {
    const file = id.startsWith(".") || id.startsWith("/") ? path.resolve(base, id) : packageCss(id);
    return { path: file, base: path.dirname(file), content: readFileSync(file, "utf8") };
  };
  const entry = path.join(FRONTEND, STYLES_ENTRY);
  const design = await __unstable__loadDesignSystem(readFileSync(entry, "utf8"), { base: path.dirname(entry), loadStylesheet });
  const cache = new Map();
  return (token) => {
    let known = cache.get(token);
    if (known === undefined) {
      known = Boolean(design.candidatesToCss([token])[0]);
      cache.set(token, known);
    }
    return known;
  };
}

function loadAllowlist() {
  const file = path.join(FRONTEND, ALLOWLIST_FILE);
  const data = JSON.parse(readFileSync(file, "utf8"));
  const problems = [];
  const entries = (data.exceptions ?? []).map((entry, i) => {
    for (const key of ["file", "rule", "pattern", "reason"]) {
      if (typeof entry[key] !== "string" || entry[key].trim() === "") problems.push(`${ALLOWLIST_FILE}: exception ${i + 1} needs a "${key}"`);
    }
    if (entry.rule && !(entry.rule in RULES)) problems.push(`${ALLOWLIST_FILE}: exception ${i + 1} names an unknown rule "${entry.rule}"`);
    if (entry.onlyWith !== undefined && !Array.isArray(entry.onlyWith)) problems.push(`${ALLOWLIST_FILE}: exception ${i + 1}: "onlyWith" must be a list`);
    return { ...entry, used: 0 };
  });
  return { entries, problems };
}

async function main(argv) {
  if (argv.includes("--rules")) {
    for (const [id, text] of Object.entries(RULES)) console.log(`${id.padEnd(18)} ${text}`);
    return 0;
  }
  const explicit = argv.filter((a) => !a.startsWith("--"));
  const candidates = explicit.length > 0 ? explicit.map((f) => path.resolve(process.cwd(), f)) : walk(path.join(FRONTEND, SCAN_ROOT), []);

  const { entries, problems } = loadAllowlist();
  const legacyClasses = loadLegacyClasses();
  const isUtility = await loadUtilityCheck();
  let scanned = 0;
  let legacy = 0;
  let tests = 0;
  const violations = [];
  for (const absolute of candidates) {
    const rel = toRel(absolute);
    if (TEST_EXEMPT.pattern.test(rel)) {
      tests++;
      continue;
    }
    const isLegacy = Boolean(legacyEntry(rel));
    if (isLegacy) {
      legacy++;
      // Legacy stylesheets define the legacy classes; only legacy code is checked.
      if (CSS_EXT.test(rel)) continue;
    } else {
      scanned++;
    }
    const text = readFileSync(absolute, "utf8");
    const ctx = { legacy: isLegacy, legacyClasses, isUtility };
    violations.push(...(CSS_EXT.test(rel) ? scanCss(rel, text) : scanCode(rel, text, ctx)));
  }

  const remaining = violations.filter((v) => {
    const entry = entries.find(
      (e) => e.file === v.file && e.rule === v.rule && e.pattern === v.match && (e.onlyWith ?? []).every((t) => v.siblings.includes(t)),
    );
    if (!entry) return true;
    entry.used++;
    return false;
  });

  remaining.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || a.column - b.column);
  for (const v of remaining) {
    console.log(`${v.file}:${v.line}:${v.column}  ${v.rule}  ${v.match}\n    ${RULES[v.rule]}`);
  }
  for (const p of problems) console.log(p);
  // An unused exception means the code changed under it; full scans only.
  const stale = explicit.length === 0 ? entries.filter((e) => e.used === 0) : [];
  for (const e of stale) {
    console.log(`${ALLOWLIST_FILE}: exception for ${e.file} (${e.rule}: ${e.pattern}) matches nothing; remove it`);
  }
  if (explicit.length === 0) {
    for (const e of LEGACY_EXEMPT.paths) {
      if (!existsSync(path.join(FRONTEND, e.path))) console.log(`note: legacy exemption ${e.path} no longer exists; remove it from LEGACY_EXEMPT`);
    }
  }

  const applied = entries.reduce((n, e) => n + e.used, 0);
  const files = new Set(remaining.map((v) => v.file)).size;
  console.log(
    `\ncheck-style-bans: ${remaining.length} violation${remaining.length === 1 ? "" : "s"}` +
      (remaining.length ? ` in ${files} file${files === 1 ? "" : "s"}` : "") +
      `; ${scanned} files scanned, ${legacy} legacy files checked for utilities only until M7, ${tests} test files skipped; ` +
      `${applied} allowlisted match${applied === 1 ? "" : "es"} from ${entries.length} exception${entries.length === 1 ? "" : "s"}.`,
  );
  return remaining.length > 0 || problems.length > 0 || stale.length > 0 ? 1 : 0;
}

try {
  process.exitCode = await main(process.argv.slice(2));
} catch (error) {
  console.error(`check-style-bans: ${error instanceof Error ? error.stack : error}`);
  process.exitCode = 2;
}
