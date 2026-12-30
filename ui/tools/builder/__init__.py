"""The site builder. ui/tools/build.py is the command; this package does the work.

  site.py     what is on the site: loads the tree, answers questions about it, writes files
  text.py     markdown -> HTML, with repairs for lists, fences, addresses, maths and topic links
  notes.py    takes the author's working log out of the deep-dive notes
  layout.py   the one page shell, page(), and the boxes around the text
  pages.py    the pages, one function for each kind
  data.py     the data for the sidebar, the search and the graph
  search.py   the index of every word
The look and the browser scripts are plain files in ui/theme/.
"""
