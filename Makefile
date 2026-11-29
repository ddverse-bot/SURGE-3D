.PHONY: smoke test download-msd download-amos prepare train eval docker-build docker-smoke
smoke:
	python -m surge3d.cli smoke
test:
	python -m pytest -q -s
download-msd:
	python -m surge3d.cli download-msd
download-amos:
	python -m surge3d.cli download-amos --n-ct 5 --n-mri 5
prepare:
	python -m surge3d.cli prepare
train:
	python -m surge3d.cli train --seed 0
eval:
	python -m surge3d.cli eval --sets amos_ct amos_mri --qualitative
docker-build:
	docker build -t surge3d .
docker-smoke: docker-build
	docker run --rm surge3d python -m surge3d.cli smoke
