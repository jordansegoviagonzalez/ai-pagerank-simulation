# --- Built-in Python modules ---

import os      # 'import' pulls in a module (a toolbox). 'os' = work with folders/files.
import random  # 'random' = randomness (choose items, weighted choices).
import re      # 're' = regular expressions (find patterns like href="...").
import sys     # 'sys' = command-line args (sys.argv), exit program (sys.exit).


# CONSTANTS (ALL CAPS by style)


DAMPING = 0.85   # 0.85 = 85% follow links; 0.15 = jump anywhere. This is the standard value.
SAMPLES = 10000  # number of random steps for the sampling PageRank method.


# The parentheses '()' hold parameters (none here).
# The colon ':' starts the function block; everything indented belongs to the function.
def main():  # 'def' defines a function. The name is 'main'.
    # 'len(sys.argv)' = how many command line parts were typed.
    # Example: "python pagerank.py corpus0" -> argv[0]="pagerank.py", argv[1]="corpus0"
    # The code checks if you gave the right number of things after the program name when you started it.
    if len(sys.argv) != 2:
        # 'sys.exit("message")' stops the whole program immediately and prints the message.
        # The string explains the required usage.
        sys.exit("Usage: python pagerank.py corpus")

    # 'crawl(sys.argv[1])' calls the function 'crawl' with the folder path (corpus).
    corpus = crawl(sys.argv[1])


    # METHOD 1: SAMPLING

    # 'sample_pagerank(...)' returns a dictionary: {page_name: probability}
    # We pass the corpus data, damping constant, and number of samples to take.
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)

    # 'print' writes text to the console (like Console.WriteLine in C#).
    # The leading 'f' means this is an "f-string": {SAMPLES} is inserted inside the text.
    print(f"PageRank Results from Sampling (n = {SAMPLES})")

    # 'sorted(ranks)' gives page names in order. We loop through them with 'for'.
    for page in sorted(ranks):
        # '{ranks[page]:.4f}' prints the number with 4 digits after the decimal.
        # '.4f' = fixed-point with 4 decimals.
        print(f"  {page}: {ranks[page]:.4f}")

    # ======================
    # METHOD 2: ITERATION
    # ======================
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    This triple-quoted string is a *docstring* (a description for readers/tools).
    It explains what the function does but does not run as code.

    Idea:
      - Look through a folder of .html files.
      - For each file, collect the links it points to.
      - Return a dict (dictionary): { "1.html": {"2.html","3.html"}, ... }
    """

    # 'pages = dict()' creates an empty dictionary. Same as {}.
    # Dictionary = key:value pairs. Here: key = page filename, value = set of linked pages.
    pages = dict()

    # 'os.listdir(directory)' gives every file name in the folder.
    for filename in os.listdir(directory):
        # Only handle files ending with ".html"
        if not filename.endswith(".html"):
            # 'continue' = skip to next loop item.
            continue

        # 'os.path.join(directory, filename)' builds the full path to the file.
        # 'with open(...) as f:' opens the file and auto-closes it after the block ends.
        with open(os.path.join(directory, filename)) as f:
            # 'f.read()' returns all text inside the file as one big string.
            contents = f.read()

            # 're.findall(pattern, text)' returns a list of every match.
            # Here we find href="...". The (...) capture group gives us the link target.
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)

            # 'set(links)' removes duplicates. '- {filename}' removes self-links.
            pages[filename] = set(links) - {filename}

    # Keep only links that point to files inside *this* corpus.
    # 'for filename in pages:' loops over the keys in the dict.
    for filename in pages:
        # This is a *set comprehension*: build a new set of links that exist in 'pages'.
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    # Return final mapping: dict of page -> set(of linked pages that exist in corpus)
    return pages


def transition_model(corpus, page, damping_factor):
    """
    Build the "next click" probability distribution for a surfer on 'page'.

    Rules:
      - With probability 'damping_factor' (e.g., 0.85): pick uniformly from links on 'page'.
      - With probability (1 - damping_factor): pick uniformly from *all* pages in the corpus.
      - If 'page' has NO links, pretend it links to *every page* equally (including itself).

    Return shape:
      { "1.html": 0.25, "2.html": 0.50, "3.html": 0.25, ... }  # sums to 1.0
    """
    # list all pages in the corpus
    pages = list(corpus.keys())
    N = len(pages)

    # start probabilities at 0 for everyone
    probs = {p: 0.0 for p in pages}

    # the actual outgoing links from the current page
    links = corpus.get(page, set())

    # CASE 1: no outgoing links -> act like it links to every page equally
    if not links:
        for p in pages:
            probs[p] = 1.0 / N
        return probs

    # CASE 2: has outgoing links
    # Part A: random jump (1 - d) spread equally to ALL pages
    jump_share = (1.0 - damping_factor) / N
    for p in pages:
        probs[p] = jump_share

    # Part B: link-following (d) spread equally among ONLY the linked pages
    link_share = damping_factor / len(links)
    for p in links:
        probs[p] += link_share

    # tiny float safety: normalize to sum to 1.0
    s = sum(probs.values())
    if s != 0:
        for p in probs:
            probs[p] /= s

    return probs


def sample_pagerank(corpus, damping_factor, n):
    """
    Estimate PageRank by "sampling" (simulating many random clicks).

    Steps:
      1) Start on a random page (first sample).
      2) Use transition_model(...) to get probabilities for the next page.
      3) Pick the next page using those probabilities (weighted random).
      4) Repeat until we have 'n' total samples.
      5) Count visits to each page; divide by n -> estimated PageRank.
    """
    # list of all pages
    pages = list(corpus.keys())

    # visit counts per page (start at 0)
    counts = {p: 0 for p in pages}

    # First sample: pick any page at random (all equal chance)
    current = random.choice(pages)
    counts[current] += 1  # we visited this page once

    # Take n-1 more steps using the transition model each time
    for _ in range(1, n):
        tm = transition_model(corpus, current, damping_factor)  # probs for next step
        # choose next page using weights from the transition model
        weights = [tm[p] for p in pages]
        current = random.choices(pages, weights=weights, k=1)[0]
        counts[current] += 1

    # Turn counts into probabilities (divide by total samples)
    total = float(n)
    ranks = {p: counts[p] / total for p in pages}

    # tiny float safety: normalize so they add to 1.0
    s = sum(ranks.values())
    if s != 0:
        for p in ranks:
            ranks[p] /= s

    return ranks


def iterate_pagerank(corpus, damping_factor):
    """
    Compute PageRank by iteration (repeat the math until stable).

    Formula per page p:
      PR(p) = (1 - d)/N + d * sum( PR(i) / NumLinks(i)  for each i that links to p )

    Notes:
      - If a page has no links, treat it as linking to ALL pages (including itself).
      - Stop when no page changes by more than 0.001 in one full update round.
    """
    # pages in corpus and count
    pages = list(corpus.keys())            # all page names
    N = len(pages)                         # number of pages
    d = damping_factor                     # usually 0.85

    # Effective out-links: if a page has no links, pretend it links to all pages
    eff_out = {p: (set(pages) if not corpus[p] else set(corpus[p])) for p in pages}

    # Build reverse edges: incoming[p] = set of pages that link to p
    incoming = {p: set() for p in pages}
    for src in pages:
        for dst in eff_out[src]:
            incoming[dst].add(src)

    # Start with equal rank for everyone (uniform distribution)
    ranks = {p: 1.0 / N for p in pages}

    # Convergence threshold
    THRESHOLD = 0.001

    # Part of the formula that is the same for all pages
    base = (1.0 - d) / N  # random-jump share per page

    # Iterate until all changes are small
    while True:
        max_change = 0.0
        new_ranks = {}

        for p in pages:
            # sum contributions from pages that link to p
            contrib = 0.0
            for src in incoming[p]:
                contrib += ranks[src] / len(eff_out[src])

            # apply the formula
            new_ranks[p] = base + d * contrib

            # track the largest change seen this round
            change = abs(new_ranks[p] - ranks[p])
            if change > max_change:
                max_change = change

        # swap in the new values
        ranks = new_ranks

        # stop when stable
        if max_change < THRESHOLD:
            break

    # tiny float safety: normalize to sum exactly to 1.0
    total = sum(ranks.values())
    if total != 0:
        for p in ranks:
            ranks[p] /= total

    return ranks


# This special check means:
# If you run this file directly (python pagerank.py ...), then run main().
# If another file imports this file, 'main()' will NOT auto-run.
if __name__ == "__main__":
    main()
