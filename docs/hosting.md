# TensorRB project site

The site in `docs/` is a standalone static site. No package manager, site generator, or build step is required to serve it. If editing the Markdown sources for compatibility, NumPy, tensors and collections, or integrations, refresh the committed HTML with `python3 scripts/render_audits.py` (Pandoc required only for that step). The start page gives a RubyGems quick start; the API reference documents the current gem version.

## Preview

From the repository root:

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs
```

Open <http://127.0.0.1:8080/> for the project page or <http://127.0.0.1:8080/api.html> for the API reference. Text, navigation, and examples are available without JavaScript; search and copy controls are enhancements.

## Publish as the repository's GitHub Pages site

[metacritical/tensor](https://github.com/metacritical/tensor) serves GitHub Pages from the root of its dedicated `gh-pages` branch. The branch contains `.nojekyll`, the HTML pages, and `assets/`. Keep source and package changes on the development branch rather than in the website snapshot.

The live site inherits the existing account-level Pages domain: <https://selfdotsend.com/tensor/> and <https://selfdotsend.com/tensor/api.html>. The GitHub repository's **About → Website** points to the HTTPS site. For changes, sync the static site files to `gh-pages` and verify both public pages and their relative assets after the Pages build succeeds.

## Optional custom subdomain

If you own a domain, use an exact hostname like `tensor.<your-domain>` (the real domain is not configured here). Set it as the custom domain in the Pages settings, and configure its DNS CNAME to `metacritical.github.io` (not the `/tensor/` URL). Follow [GitHub's custom-domain instructions](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site/managing-a-custom-domain-for-your-github-pages-site), verify the domain under the account, and enable HTTPS after DNS and certificates are ready. Do not add a placeholder `CNAME` file or change DNS until the hostname is confirmed.
