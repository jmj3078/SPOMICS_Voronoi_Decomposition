from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("spomics-voronoi")
except PackageNotFoundError:
    __version__ = "0.1.0"
