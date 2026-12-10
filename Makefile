.PHONY: install test serve hardware dashboard
install:
	python3 -m pip install -e '.[api,test]'
test:
	python3 -m pytest
serve:
	python3 -m memflow.cli serve
hardware:
	python3 -m memflow.cli hardware
dashboard:
	cd frontend && npm run dev
