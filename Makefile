all: clean install test

install:
	poetry install --with dev --all-extras
	poetry run python -c "import nltk; nltk.download('punkt_tab', quiet=True)"

lint:
	poetry run flake8 shingles --count --show-source --statistics

pre-commit:
	poetry run pre-commit install
	poetry run pre-commit run -a

typecheck:
	poetry run mypy --strict shingles

test:
	poetry run pytest -v --capture=sys --cov=shingles --cov-report=lcov

build:
	poetry build

release:
	poetry run cz bump

clean:
	rm -fr build/
	rm -fr dist/
	rm -fr .eggs/
	find . -name '*.egg-info' -exec rm -fr {} +
	find . -name '*.egg' -exec rm -f {} +
	find . -name '*.pyc' -exec rm -f {} +
	find . -name '*.pyo' -exec rm -f {} +
	find . -name '*~' -exec rm -f {} +
	find . -name '__pycache__' -exec rm -fr {} +

documentation:
	zensical build
	putfs sync --delete ./site putfs://static.darc.zone/darc.li/docs/shingles
