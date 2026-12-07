# Sphinx extension that writes the notebook gallery page and its thumbnails.
# Modified from the pymc project, which modified the seaborn project, which modified the mpld3 project.

import base64
import json
import os
import subprocess
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image
from sphinx.util import logging as sphinx_logging


logger = sphinx_logging.getLogger(__name__)

HEAD = """
Example Gallery
===============

.. toctree::
   :hidden:

"""

SECTION_TEMPLATE = """
.. _gallery-{section_id}:

{section_title}
{underlines}

.. grid:: 1 2 3 3
   :gutter: 4

"""

ITEM_TEMPLATE = """
   .. grid-item-card:: :doc:`{doc_name}`
      :img-top: {image}
      :link: {doc_reference}
      :link-type: {link_type}
      :shadow: none
"""

folder_title_map = {
    "introduction": "Introduction",
    "rewrites": "Graph Rewriting",
    "autodiff": "Automatic Differentiation",
    "scan": "Looping in PyTensor",
    "optimize": "Optimization in PyTensor",
    "applications": "Case Studies",
}

# Cell tag that picks the cell whose first image becomes the notebook's gallery thumbnail. Tag the same
# cell `remove-cell` to keep it off the rendered page; its output stays in the notebook for extraction.
THUMBNAIL_TAG = "gallery-thumbnail"


def _cell_images(cell):
    return [
        output["data"]["image/png"]
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]


def is_tracked_by_git(filepath):
    # Git indexes a symlink as one entry and reports nothing for paths that run through it, so resolve
    # first. A git hook exports GIT_DIR, and with GIT_DIR set git takes the current directory, here the
    # Sphinx source directory, as the top of the work tree, so every notebook would fall outside it.
    # Dropping it lets git find the repository.
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("GIT_DIR", "GIT_WORK_TREE")
    }
    try:
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(Path(filepath).resolve())],
            capture_output=True,
            check=False,
            env=env,
        )
    except FileNotFoundError:
        return True
    return result.returncode == 0


def write_placeholder(outfile, title, width=275, height=275):
    """Write a plain thumbnail carrying the notebook name, for notebooks with no image output."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1), frameon=False, xticks=[], yticks=[])
    ax.text(
        0.5,
        0.5,
        title.replace("_", " "),
        ha="center",
        va="center",
        wrap=True,
        fontsize=14,
    )
    fig.savefig(outfile, dpi=dpi)
    plt.close(fig)


def create_thumbnail(infile, width=275, height=275, cx=0.5, cy=0.5, border=4):
    """Overwrite `infile` with a centered square crop of itself, resized to `width` x `height`."""
    im = image.imread(infile)
    if im.ndim == 2:
        im = np.stack([im, im, im], axis=-1)
    rows, cols = im.shape[:2]
    size = min(rows, cols)
    if size == cols:
        xslice = slice(0, size)
        ymin = min(max(0, int(cy * rows - size // 2)), rows - size)
        yslice = slice(ymin, ymin + size)
    else:
        yslice = slice(0, size)
        xmin = min(max(0, int(cx * cols - size // 2)), cols - size)
        xslice = slice(xmin, xmin + size)
    thumb = im[yslice, xslice]
    thumb[:border, :, :3] = thumb[-border:, :, :3] = 0
    thumb[:, :border, :3] = thumb[:, -border:, :3] = 0

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)

    ax = fig.add_axes((0, 0, 1, 1), aspect="auto", frameon=False, xticks=[], yticks=[])
    ax.imshow(thumb, aspect="auto", resample=True, interpolation="bilinear")
    fig.savefig(infile, dpi=dpi)
    plt.close(fig)


class NotebookGenerator:
    """Extract the gallery thumbnail of one notebook."""

    def __init__(self, filename, thumbnail_dir):
        self.basename = Path(filename).name
        self.stripped_name = Path(filename).stem
        self.png_path = Path(thumbnail_dir) / f"{self.stripped_name}.png"

        with filename.open(encoding="utf-8") as fid:
            self.json_source = json.load(fid)

    def extract_preview_pic(self):
        """Return the first image of the cell tagged ``THUMBNAIL_TAG``, or else the last image in the notebook."""
        cells = self.json_source["cells"]
        tagged_cells = [
            cell
            for cell in cells
            if THUMBNAIL_TAG in cell.get("metadata", {}).get("tags", [])
        ]
        if tagged_cells:
            tagged_pics = _cell_images(tagged_cells[0])
            if tagged_pics:
                return base64.b64decode(tagged_pics[0])
            logger.warning(
                f"The cell tagged {THUMBNAIL_TAG!r} in {self.basename} has no image output, using the last image",
                type="thumbnail_extractor",
            )

        pics = [pic for cell in cells for pic in _cell_images(cell)]
        if pics:
            return base64.b64decode(pics[-1])
        return None

    def gen_previews(self):
        if self.png_path.exists():
            logger.info(
                f"Custom thumbnail already exists for {self.basename}, skipping extraction",
                type="thumbnail_extractor",
            )
            return

        preview = self.extract_preview_pic()
        if preview is not None:
            with self.png_path.open("wb") as buff:
                buff.write(preview)
        else:
            logger.info(
                f"Didn't find any pictures in {self.basename}, using a placeholder thumbnail",
                type="thumbnail_extractor",
            )
            write_placeholder(self.png_path, self.stripped_name)
        create_thumbnail(self.png_path)


def main(app):
    logger.info("Starting thumbnail extractor.")

    working_dir = Path.cwd()
    os.chdir(app.builder.srcdir)
    try:
        write_gallery()
    finally:
        os.chdir(working_dir)


def write_gallery():
    """Write gallery/gallery.rst and the thumbnails, relative to the Sphinx source directory."""
    toc_entries = []
    sections = []

    for folder, title in folder_title_map.items():
        sections.append(
            SECTION_TEMPLATE.format(
                section_title=title, section_id=folder, underlines="-" * len(title)
            )
        )

        thumbnail_dir = Path("_thumbnails") / folder
        thumbnail_dir.mkdir(parents=True, exist_ok=True)

        for nb_path in sorted(Path("gallery", folder).glob("*.ipynb")):
            if not is_tracked_by_git(nb_path):
                logger.info(
                    f"Skipping {nb_path.name}, not tracked by git",
                    type="thumbnail_extractor",
                )
                continue

            nbg = NotebookGenerator(filename=nb_path, thumbnail_dir=thumbnail_dir)
            nbg.gen_previews()

            doc_name = f"{folder}/{nbg.stripped_name}"
            toc_entries.append(f"   {doc_name}")
            sections.append(
                ITEM_TEMPLATE.format(
                    doc_name=doc_name,
                    image=f"/{nbg.png_path}",
                    doc_reference=doc_name,
                    link_type="doc",
                )
            )

    with Path("gallery", "gallery.rst").open("w", encoding="utf-8") as f:
        f.write(HEAD + "\n".join(toc_entries) + "\n" + "\n".join(sections))


def setup(app):
    app.connect("builder-inited", main)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
