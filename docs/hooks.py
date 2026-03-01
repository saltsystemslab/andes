"""
MkDocs hook to copy Doxygen output to the site
"""
import shutil
import os
from pathlib import Path

def on_post_build(config, **kwargs):
    """
    Copy Doxygen HTML output to the MkDocs site after build
    """
    # Source: Doxygen output directory
    doxygen_src = Path("doxygen_output/html")
    
    # Destination: MkDocs site directory
    site_dir = Path(config['site_dir'])
    doxygen_dest = site_dir / "doxygen" / "html"
    
    # Copy if Doxygen output exists
    if doxygen_src.exists():
        print(f"Copying Doxygen output from {doxygen_src} to {doxygen_dest}")
        if doxygen_dest.exists():
            shutil.rmtree(doxygen_dest)
        shutil.copytree(doxygen_src, doxygen_dest)
    else:
        print(f"Warning: Doxygen output not found at {doxygen_src}")
        print("Run 'doxygen Doxyfile' to generate API documentation")
