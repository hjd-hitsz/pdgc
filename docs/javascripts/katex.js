function renderKaTeX(root) {
  if (typeof renderMathInElement === "undefined" || !root) {
    return;
  }
  renderMathInElement(root, {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "$", right: "$", display: false },
      { left: "\\(", right: "\\)", display: false },
      { left: "\\[", right: "\\]", display: true },
    ],
    throwOnError: false,
  });
}

document$.subscribe(({ body }) => {
  renderKaTeX(body);
});
