// Developed by MD Shefatullah Bin Sadik.
// ScamShield BD in the browser: the same steps as the Python pipeline, for the
// static website. All patterns, tables and weights come from model.json, which
// `python -m scamshield site` writes from the Python code and a trained model.
// scripts/check_site_parity.py compares the two.
(function (root) {
"use strict";

const BN_FIRST = 0x0980, BN_LAST = 0x09FF;
const round4 = v => Math.round(v * 1e4) / 1e4;
const sigmoid = z => 1 / (1 + Math.exp(-z));
const logit = p => { const c = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.log(c / (1 - c)); };

function createEngine(model) {
  const n = model.normalize;
  const rx = source => new RegExp(source, "gu");
  const count = (s, pattern) => (s.match(pattern) || []).length;
  const invisible = rx(n.invisible), url = rx(n.url), email = rx(n.email), phone = rx(n.phone);
  const masked = rx(n.masked), number = rx(n.number), spaced = rx(n.spaced), repeat = rx(n.repeat);
  const space = rx(n.space), leetToken = new RegExp(n.leet_token, "u"), wordToken = rx(n.word_token);
  const indicators = model.indicators.map(i => ({...i, re: rx(i.pattern)}));
  const greeting = rx(model.greeting);

  /* ---------- text cleaning (scamshield/text/normalize.py) ---------- */
  function deobfuscate(text) {
    let s = String(text ?? "").normalize("NFKC").replace(invisible, "");
    s = Array.from(s, c => n.translate[c] ?? c).join("").toLowerCase();
    s = s.replace(/hxxp/g, "http").replace(/\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\)/g, ".").replace(/\[:\]/g, ":");
    s = s.replace(spaced, m => m.replace(/[ .\-_*]/g, ""));
    s = s.replace(space, " ").trim();
    return s.split(" ").map(tok => {
      const isEmail = tok.includes("@") && tok.split("@").pop().includes(".");
      return !isEmail && leetToken.test(tok) ? Array.from(tok, c => n.leet[c] ?? c).join("") : tok;
    }).join(" ");
  }

  function mask(s) {
    return s.replace(email, " xemailx ").replace(url, " xurlx ").replace(phone, " xphonex ")
      .replace(masked, " xidx ").replace(number, " xnumx ").replace(repeat, "$1$1")
      .replace(space, " ").trim();
  }

  const normalize = text => mask(deobfuscate(text));

  /* ---------- features ---------- */
  function charGrams(text, [lo, hi]) {
    const grams = [];
    for (const word of text.split(/\s+/u)) {
      if (!word) continue;
      const chars = Array.from(" " + word + " ");
      for (let size = lo; size <= hi; size++) {
        let at = 0;
        grams.push(chars.slice(0, size).join(""));
        while (at + size < chars.length) { at++; grams.push(chars.slice(at, at + size).join("")); }
        if (at === 0) break; // a word shorter than the n-gram counts once
      }
    }
    return grams;
  }

  function wordGrams(text, [lo, hi]) {
    const tokens = text.match(wordToken) || [], grams = [];
    for (let size = lo; size <= hi; size++)
      for (let i = 0; i + size <= tokens.length; i++) grams.push(tokens.slice(i, i + size).join(" "));
    return grams;
  }

  // Sublinear TF-IDF with L2 length normalization, then the dot product with the weights.
  function tfidfScore(grams, block) {
    const counts = new Map();
    for (const g of grams) {
      const j = block.index.get(g);
      if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
    }
    let dot = 0, sq = 0;
    for (const [j, c] of counts) {
      const v = (1 + Math.log(c)) * block.idf[j];
      dot += v * block.coef[j];
      sq += v * v;
    }
    return sq ? dot / Math.sqrt(sq) : 0;
  }

  function signalValues(s) {
    const flags = indicators.map(i => Math.min(count(s, i.re), 3));
    flags.push(Math.min(count(s, url), 3), Math.min(count(s, phone), 3), Math.min(count(s, email), 3));
    const all = Array.from(s), chars = all.filter(c => !/\s/u.test(c)), total = Math.max(chars.length, 1);
    let bangla = 0, latin = 0, digit = 0;
    for (const c of chars) {
      const code = c.codePointAt(0), low = c.toLowerCase();
      if (code >= BN_FIRST && code <= BN_LAST) bangla++;
      if (low >= "a" && low <= "z") latin++;
      if (/\p{Nd}/u.test(c)) digit++;
    }
    flags.push(Math.log1p(all.length), bangla / total, latin / total, digit / total,
               Math.min(s.split("!").length - 1, 5));
    return flags;
  }

  const stages = {};
  for (const [name, st] of Object.entries(model.stages)) {
    const block = b => ({...b, index: new Map(b.terms.map((term, j) => [term, j]))});
    stages[name] = {...st, char: block(st.char), word: block(st.word)};
  }

  // Probability of the positive class of one stage, from cleaned texts.
  function proba(stage, clean, plain) {
    let f = stage.intercept + tfidfScore(charGrams(clean, stage.char.ngram), stage.char)
                            + tfidfScore(wordGrams(clean, stage.word.ngram), stage.word);
    signalValues(plain).forEach((v, k) => {
      f += stage.ind.coef[k] * Math.min(Math.max(v / stage.ind.max[k], 0), 1);
    });
    return sigmoid(-(stage.a * f + stage.b));
  }

  const scamProba = text => { const s = deobfuscate(text); return proba(stages.scam, mask(s), s); };

  /* ---------- reasons and verdict ---------- */
  function reasons(s) {
    const found = indicators.filter(i => {
      if (!count(s, i.re)) return false;
      // A greeting alone is not a prize offer.
      return i.name !== "prize" || count(s.replace(greeting, " "), i.re) > 0;
    }).map(i => i.explanation);
    if (count(s, url)) found.push(model.link_explanation);
    if (count(s, phone)) found.push(model.phone_explanation);
    return found;
  }

  function predict(text) {
    const s = deobfuscate(text), clean = mask(s);
    const p1 = proba(stages.scam, clean, s);
    const q = stages.promo ? proba(stages.promo, clean, s) : 0;
    const probs = {HAM: (1 - p1) * (1 - q), PROMO: (1 - p1) * q, SCAM: p1};
    const words = String(text).split(/\s+/u).filter(Boolean);
    let effects = [];
    if (words.length > 1 && words.length <= 60) {
      const base = logit(p1);
      effects = words.map((word, i) => ({
        word, effect: round4(base - logit(scamProba(words.filter((_, k) => k !== i).join(" "))))
      })).sort((x, y) => Math.abs(y.effect) - Math.abs(x.effect)).slice(0, 12);
    }
    const {low, high} = model.bands;
    return {
      label: p1 >= model.threshold ? "SCAM" : probs.PROMO > probs.HAM ? "PROMO" : "HAM",
      probabilities: {HAM: round4(probs.HAM), PROMO: round4(probs.PROMO), SCAM: round4(probs.SCAM)},
      scam_probability: round4(p1),
      risk_band: p1 >= high ? "high" : p1 >= low ? "medium" : "low",
      reasons: reasons(s),
      word_effects: effects,
      normalized: clean
    };
  }

  return {predict, scamProba, normalize, deobfuscate};
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {createEngine};
} else {
  // In the page: the same three calls the web server answers.
  const loading = fetch("model.json").then(r => {
    if (!r.ok) throw new Error("model.json " + r.status);
    return r.json();
  }).then(m => ({model: m, engine: createEngine(m)}));
  loading.catch(() => {});
  root.ScamShield = {
    local: true,
    predict: text => loading.then(({engine}) => engine.predict(text)),
    stats: () => loading.then(({model}) => model.stats),
    health: () => loading.then(() => true, () => false)
  };
}
})(typeof window !== "undefined" ? window : globalThis);
