# PunctumOmni project page

Static draft for the GitHub Pages project website. No build step or external JavaScript dependencies are required.

From the repository root, preview with:

```bash
cd website
python3 -m http.server 8000
```

Open `http://localhost:8000`. When running on a remote machine, forward port 8000 through your IDE or SSH first.

- `index.html`: page text, author links, resource links, and sections.
- `assets/css/style.css`: desktop and mobile layout.
- `assets/js/data.js`: curated examples and reported result values.
- `assets/js/main.js`: example tabs, table filtering, mobile navigation, and figure enlargement.
- `assets/images/`: logo and paper figures.
- `assets/videos/`: local video drafts, excluded from Git.

Paper and arXiv links are pending. The results table currently shows PunctumOmni models and their corresponding bases. Citation details and the complete baseline comparison can be added before publication.

The draft is not deployed. The intended GitHub Pages address is `https://abdurad.github.io/PunctumOmni/`.
