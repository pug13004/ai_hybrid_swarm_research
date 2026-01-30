PAPER = research_paper_swarm_ai_complete
TEX = $(PAPER).tex
PDF = $(PAPER).pdf

all: $(PDF)

$(PDF): $(TEX)
	latexmk -pdf -outdir=build $(TEX)

clean:
	latexmk -C
