# make setup | site | serve | test | check | width
.PHONY: setup site serve test check width

setup:            ## install the one Python package that the build needs
	python -m pip install -r ui/requirements.txt

site:             ## build the site into _site/
	python ui/tools/build.py content _site

serve: site       ## build it and open http://localhost:8000/
	python -m http.server -d _site 8000

test:             ## test the build code
	python -m unittest discover ui/tests

check: test site  ## everything that a pull request must pass, except the phone-width check
	python ui/tools/check_diagrams.py content
	python ui/tools/check_lessons.py --merged
	python ui/tools/tracker.py check
	python ui/tools/check_lessons.py --built _site
	python ui/tools/check_text.py _site
	python ui/tools/check_site.py _site
	node ui/tools/check_search.js _site

width: site       ## no page may scroll sideways on a phone (needs Chrome)
	python ui/tools/check_width.py _site
