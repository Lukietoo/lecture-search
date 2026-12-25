// Stands in for the Python server on an exported page: search, files and the player.
// Mirrors search.py and export.py. tests/test_export.py checks that they agree.
"use strict";
const site = (() => {
  const STOP = new Set(("a an and are as at be by do does for from how i in is it of on or that the this to " +
    "was we what when where which who why will with you your did can he she they explain").split(" "));
  let data, passages, table, vectors, ids;

  const tokens = text => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter(t => !STOP.has(t));

  function prepare(json, passageBytes) {
    data = json; vectors = new Int8Array(passageBytes);
    ids = new Map(data.pieces.map((p, i) => [p, i]));
    let at = 0;
    passages = data.course.flatMap(r => r.passages.map(([start, end, text, board]) => {
      const counts = new Map(); let length = 0;
      for (const t of tokens([text, ...board].join(" "))) { counts.set(t, (counts.get(t) || 0) + 1); length++; }
      return { of: r, at: at++, start, end, text, board, counts, length };
    }));
  }

  function keywords(query, passages) {                                   // bm25
    const average = passages.reduce((n, p) => n + p.length, 0) / passages.length || 1, scores = new Float64Array(passages.length);
    for (const term of new Set(tokens(query))) {
      const found = passages.reduce((n, p) => n + p.counts.has(term), 0);
      if (!found) continue;
      const rare = Math.log(1 + (passages.length - found + .5) / (found + .5));
      passages.forEach((p, i) => { const n = p.counts.get(term) || 0;
        scores[i] += rare * n * 2.5 / (n + 1.5 * (.25 + .75 * p.length / average)); });
    }
    return scores;
  }

  function pieces(text) {                                      // BERT's word pieces
    const clean = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
    const out = [];
    for (const word of clean.match(/[\p{P}$+<=>^`|~]|[^\s\p{P}$+<=>^`|~]+/gu) || []) {
      const mine = []; let from = 0;
      while (from < word.length) {
        let to = word.length;
        while (to > from && !ids.has((from ? "##" : "") + word.slice(from, to))) to--;
        if (to === from) break;
        mine.push(ids.get((from ? "##" : "") + word.slice(from, to))); from = to;
      }
      if (from === word.length) out.push(...mine);
    }
    return out;
  }

  function meaning(query, passages) {
    const size = data.size, sum = new Float64Array(size), scores = new Float64Array(passages.length);
    for (const id of pieces(query)) for (let k = 0; k < size; k++) sum[k] += table[id * size + k];
    const long = Math.hypot(...sum);
    if (long) passages.forEach((p, i) => { let dot = 0; for (let k = 0; k < size; k++) dot += vectors[p.at * size + k] * sum[k]; scores[i] = dot / long / 127; });
    return scores;
  }

  function search(query, top = 5, course = "") {
    const words = new Set(tokens(query)), here = course ? passages.filter(p => p.of.course === course) : passages;
    if (!words.size || !here.length) return [];
    const key = keywords(query, here), best = Math.max(...key), near = table ? meaning(query, here) : new Float64Array(here.length);
    const total = near.map((s, i) => s + (best ? data.weight * key[i] / best : 0));
    const mostWords = here.some(p => [...words].filter(w => p.counts.has(w)).length > words.size / 2);
    const weak = !mostWords && (table ? Math.max(...near) < data.weak : true), kept = [];
    if (!table && !best) return [];
    for (const i of [...here.keys()].sort((a, b) => total[b] - total[a] || a - b)) {
      const p = here[i];
      if (kept.some(k => k.recording === p.of.name && p.start < k.end && k.start < p.end)) continue;
      kept.push({ recording: p.of.name, start: p.start, end: p.end, text: p.text, board: p.board, score: total[i], weak,
        lines: lines(p.of).filter(l => p.start <= l.start && l.end <= p.end) });
      if (kept.length === top) break;
    }
    return kept;
  }

  const lines = r => r.lines.map(([start, end, text]) => ({ start, end, text }));
  const get = async (path, kind) => { const r = await fetch(path); if (!r.ok) throw new Error(path + " " + r.status); return r[kind](); };
  let loading;

  return {
    get credit() { return data.credit; },
    get examples() { return data.examples; },
    prepare, search, pieces, set table(bytes) { table = new Int8Array(bytes); },
    async course() {
      const [json, bytes] = await Promise.all([get("course.json", "json"), get("passages.bin", "arrayBuffer")]);
      prepare(json, bytes);
      loading = get("words.bin", "arrayBuffer").then(b => { table = new Int8Array(b); }).catch(() => {});   // keywords still work without it
      return data.course;
    },
    async ask(q, course) { await loading; return search(q, 5, course); },
    async lines(r) { return lines(r); },
    file: (r, path) => "files/" + encodeURIComponent(r.name) + "/" + path,
    media: r => "files/" + encodeURIComponent(r.name) + "/" + r.media,
  };
})();

// A YouTube video that answers to the parts of <video> the page uses.
class YouTubePlayer {
  constructor(box) {
    this.box = box; this.time = 0; this.wanted = false; this.ready = false;
    setInterval(() => { if (this.ready && this.id && this.wanted) this.ontimeupdate?.(); }, 200);
  }
  load(id) {
    if (this.id === id) return;
    this.id = id;
    if (this.ready) return;
    if (this.asked) return;
    this.asked = true;
    window.onYouTubeIframeAPIReady = () => {
      const spot = document.createElement("div"); this.box.append(spot);
      this.player = new YT.Player(spot, { host: "https://www.youtube-nocookie.com", videoId: this.id, width: "100%", height: "100%",
        playerVars: { start: Math.floor(this.time), playsinline: 1, rel: 0 },
        events: { onReady: () => { this.ready = true; this.shown = this.id; this.go(); }, onError: () => this.onerror?.() } });
    };
    const s = document.createElement("script"); s.src = "https://www.youtube.com/iframe_api"; s.onerror = () => this.onerror?.(); document.head.append(s);
  }
  go() {
    if (!this.ready) return;
    const what = { videoId: this.id, startSeconds: this.time };
    if (this.wanted) this.player.loadVideoById(what); else this.player.cueVideoById(what);
    this.shown = this.id; this.jumped = Date.now();
  }
  get currentTime() {
    const now = this.ready && this.wanted && Date.now() - this.jumped > 700 ? this.player.getCurrentTime() : 0;
    return now || this.time;
  }
  set currentTime(t) { this.time = t; if (this.ready) { clearTimeout(this.soon); this.soon = setTimeout(() => this.go(), 0); } this.ontimeupdate?.(); }
  play() { const was = this.wanted; this.wanted = true; if (this.ready && !was) { clearTimeout(this.soon); this.soon = setTimeout(() => this.go(), 0); } return Promise.resolve(); }
  pause() { if (this.ready && this.wanted) this.time = this.currentTime; this.wanted = false; if (this.ready) this.player.pauseVideo(); }
}

if (typeof module !== "undefined") module.exports = site;
