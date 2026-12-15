# Tools for scripts/heights.py: reading Lantmäteriet's laser points, ground model
# and building footprints. All permissive licences: numpy (BSD-3-Clause),
# laspy (BSD-2-Clause), lazrs (MIT), shapely (BSD-3-Clause), pyogrio (MIT),
# rasterio (BSD-3-Clause), pyproj (MIT).
FROM python:3.12-slim
# rasterio's bundled GDAL needs libexpat, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    numpy==2.* "laspy[lazrs]==2.*" shapely==2.* pyogrio rasterio pyproj
# For scripts/match_photos.py: COLMAP's structure from motion (BSD-3-Clause).
# Its panorama pipeline cuts the 360° pictures up with OpenCV (Apache-2.0) and
# Pillow (MIT-CMU).
RUN pip install --no-cache-dir pycolmap==4.2.1 opencv-python-headless pillow
WORKDIR /repo
