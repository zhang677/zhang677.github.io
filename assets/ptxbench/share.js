// "Copy short link": shortens the current URL (the selection lives in the hash) with is.gd as is.gd/ptxbench_xxxxxx.
// The name is a hash of the URL, so the same selection always gets the same link. If the name is taken by another
// URL, retry with a salted hash, then fall back to a random is.gd name, and finally to the full URL.
(() => {
  "use strict";
  const button = document.querySelector(".share-button");
  const status = document.querySelector(".share-status");
  if (!button || !status) return;

  const PREFIX = "ptxbench_";   // is.gd names allow only letters, digits and underscores (5-30 characters)
  const TRIES = 3;
  const cache = new Map();      // long URL -> short URL
  let shownFor = null;          // the URL the status message describes

  // FNV-1a (32-bit) folded into 6 base-36 characters.
  const code = (text) => {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
    return ((h >>> 0) % 36 ** 6).toString(36).padStart(6, "0");
  };

  const api = async (endpoint, params) => {
    const r = await fetch(`https://is.gd/${endpoint}.php?` + new URLSearchParams({format: "json", ...params}));
    if (!r.ok) throw new Error(`is.gd returned HTTP ${r.status}`);
    return r.json();
  };

  const createShort = async (url) => {
    for (let i = 0; i < TRIES; i++) {
      const name = PREFIX + code(i ? `${url}#${i}` : url);
      const made = await api("create", {url, shorturl: name});
      if (made.shorturl) return made.shorturl;
      if (made.errorcode !== 2) throw new Error(made.errormessage || "is.gd error");
      // The name is taken: reuse it if it already points here (someone shared this view before).
      const found = await api("forward", {shorturl: name});
      if (found.url === url) return "https://is.gd/" + name;
    }
    const made = await api("create", {url});
    if (made.shorturl) return made.shorturl;
    throw new Error(made.errormessage || "is.gd error");
  };

  // Always resolves: {link, short, error}.
  const shorten = (url) => {
    if (cache.has(url)) return Promise.resolve({link: cache.get(url), short: true});
    return createShort(url).then(
      (link) => { cache.set(url, link); return {link, short: true}; },
      (err) => ({link: url, short: false, error: err.message}));
  };

  // Start the clipboard write inside the click itself (Safari rejects writes made after an await).
  const copy = (pending) => {
    if (navigator.clipboard?.write && window.ClipboardItem) {
      const blob = pending.then((r) => new Blob([r.link], {type: "text/plain"}));
      return navigator.clipboard.write([new ClipboardItem({"text/plain": blob})]).then(() => true, () => false);
    }
    return pending.then((r) => navigator.clipboard.writeText(r.link)).then(() => true, () => false);
  };

  const show = (url, {link, short, error}, copied) => {
    shownFor = url;
    status.replaceChildren();
    if (!copied) {   // let the reader copy it by hand
      const box = Object.assign(document.createElement("input"), {readOnly: true, value: link, className: "share-box"});
      box.setAttribute("aria-label", short ? "Short link" : "Link");
      status.append(box);
      box.focus();
      box.select();
      if (!short) status.append(` is.gd failed (${error}).`);
      return;
    }
    if (short) {
      const a = Object.assign(document.createElement("a"), {href: link, textContent: link.replace(/^https?:\/\//, "")});
      status.append("Copied ", a);
    } else {
      status.append(`is.gd failed (${error}); copied the full link.`);
    }
  };

  button.addEventListener("click", async () => {
    const url = location.href;
    const pending = shorten(url);
    const copied = copy(pending);
    button.disabled = true;
    status.textContent = "Shortening…";
    try {
      show(url, await pending, await copied);
    } finally {
      button.disabled = false;
    }
  });

  // The pages update the hash with history.replaceState (no hashchange event), so clear a stale link after clicks.
  const clearIfStale = () => { if (shownFor && location.href !== shownFor) { shownFor = null; status.replaceChildren(); } };
  document.addEventListener("click", () => setTimeout(clearIfStale));
  addEventListener("hashchange", clearIfStale);
})();
