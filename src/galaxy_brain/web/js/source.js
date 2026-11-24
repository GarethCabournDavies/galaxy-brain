// Where the pages get their data. With the exhibit server ("server" mode) it
// comes from the /api endpoints; in the static web build ("static" mode, set
// on <html data-mode>) it comes from JSON files generated at build time.
export const STATIC = document.documentElement.dataset.mode === "static";

const getJSON = async (url) => (await fetch(url)).json();

export const getMeta = () => getJSON(STATIC ? "static/data/meta.json" : "api/meta");
export const getGalaxyImages = () => getJSON(STATIC ? "static/data/galaxy-images.json" : "api/galaxy-images");

let demos = null;
export async function getDemo() {
  if (!STATIC) return getJSON("api/demo");
  demos = demos || (await getJSON("static/data/demos.json"));
  return demos[Math.floor(Math.random() * demos.length)];
}
