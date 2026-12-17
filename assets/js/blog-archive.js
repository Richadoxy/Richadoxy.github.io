const filters = [...document.querySelectorAll(".archive-filter")];
const series = [...document.querySelectorAll(".archive-series")];
const notes = [...document.querySelectorAll(".archive-post")].map((post) => ({
  post,
  text: (post.textContent + " " + post.querySelector("a").getAttribute("href")).toLowerCase(),
  volume: post.closest(".archive-series").id,
}));
const search = document.querySelector("#archive-search");
const count = document.querySelector(".archive-tools output");
const empty = document.querySelector(".archive-empty");

function showNotes() {
  const active = series.find((section) => "#" + section.id === location.hash);
  const words = search.value.trim().toLowerCase().split(/\s+/);
  let total = 0;
  let visible = 0;
  for (const link of filters) {
    if (link.hash === (active ? location.hash : "#catalog")) {
      link.setAttribute("aria-current", "location");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  for (const {post, text, volume} of notes) {
    const inScope = !active || volume === active.id;
    post.hidden = !inScope || !words.every((word) => text.includes(word));
    if (inScope) total++;
    if (!post.hidden) visible++;
  }
  for (const section of series) {
    section.hidden = !section.querySelector(".archive-post:not([hidden])");
  }
  count.value = visible + " / " + total;
  empty.hidden = visible !== 0;
}

search.form.hidden = false;
search.form.addEventListener("submit", (event) => event.preventDefault());
search.addEventListener("input", showNotes);
window.addEventListener("hashchange", () => {
  showNotes();
  // A different volume can be hidden when the browser first follows the link.
  if (filters.some((link) => link.hash === location.hash)) {
    document.querySelector("#catalog").scrollIntoView();
  }
});
showNotes();
