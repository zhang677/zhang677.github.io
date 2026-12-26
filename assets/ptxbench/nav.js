// PTXBench page tabs: each page keeps its selection in the URL hash; the tabs return to the last selection seen on
// the other pages (per browser, best effort: storage may be unavailable).
(() => {
  "use strict";
  const BASE = {index: "/ptxbench/", benchmark: "/ptxbench/benchmark/", "data-recipes": "/ptxbench/data-recipes/"};
  const key = (page) => "ptxbench:hash:" + page;
  const load = (page) => { try { return localStorage.getItem(key(page)) || ""; } catch (e) { return ""; } };
  const save = (page, hash) => { try { localStorage.setItem(key(page), hash); } catch (e) { /* ignore */ } };
  const here = document.body.dataset.page;
  const remember = () => { if (BASE[here] && location.hash.length > 1) save(here, location.hash); };

  document.querySelectorAll("a[data-page]").forEach((a) => {
    const page = a.dataset.page;
    if (page === here) a.setAttribute("aria-current", "page");
    const refresh = () => { a.href = BASE[page] + (page === here ? location.hash : load(page)); };
    refresh();
    a.addEventListener("pointerenter", () => { remember(); refresh(); });
    a.addEventListener("focus", () => { remember(); refresh(); });
    a.addEventListener("click", () => { remember(); refresh(); });
  });
  addEventListener("pagehide", remember);
})();
