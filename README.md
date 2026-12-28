# Sathya Krishnan Suresh

A Hugo site for [skandml.github.io](https://skandml.github.io/).

## Preview locally

Install [Hugo](https://gohugo.io/installation/). GitHub Actions uses Hugo 0.173.2. Run the following from the repository root.

```sh
hugo server -D
```

Open [localhost:1313](http://localhost:1313/). Run `hugo --gc --minify --panicOnWarning` to build the production site into `public/`.

## Publish an article

```sh
hugo new content writing/my-article/index.md
```

Fill in the title, publication date, description, and tags, then write the article in Markdown. Set `formats` to `["Engineering notes"]` or `["Deep dives"]`. Preview the draft locally, set `draft: false`, then commit and push. The writing index, relevant tag and format pages, and the [RSS feed](https://skandml.github.io/writing/index.xml) update from the same file.

Use language identifiers on fenced code blocks for highlighting. Write tables with Markdown pipes and images with descriptive alt text. Put article images next to `index.md` and link to them with paths such as `![Diagram of the cache layout](cache-layout.png)`.

Use `\( ... \)` for inline LaTeX and `$$` fences on their own lines for display math. Hugo renders this to native MathML at build time.

To add an externally published piece, copy one of the existing link entries in `content/writing/` and update its metadata. Keep `build.render: link` and `sitemap.disable: true` so the entry appears in writing, tag, and format lists without generating a local article page or sitemap entry. The Towards Data Science entry displays only the verified month. Its internal sort date is the date of the author’s public announcement.

## Deploy on GitHub Pages

In the `SkAndMl/skandml.github.io` repository, open **Settings → Pages** and select **GitHub Actions** as the source. The included workflow builds and deploys on pushes to `main`. It can also be run manually from **Actions**. Commit the Hugo source files and leave the generated `public/` directory ignored.

Projects and profile links live in `data/projects.toml` and `data/profiles.toml`. The introduction and background are in `content/_index.md` and `content/about.md`. The site uses one stylesheet at `static/css/site.css`.
