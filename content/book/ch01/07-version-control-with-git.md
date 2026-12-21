# Version Control with Git

*Deep Dive — Tool & Internals*

## Idea
Git is simple inside: content-addressed objects (blobs, trees, commits) plus small ref files. When you see this model, branches, merge, rebase and the rescue tools (reflog, bisect, stash, reset) stop feeling like magic, and you can keep big ML data out of Git.

## Picture
```mermaid
flowchart LR
    accTitle: Version Control with Git
    accDescr: Flowchart: Working directory; Staging area (index); Repository .git; Commit; Tree; Blob (content only); ...
  A["Working directory"] -->|"git add"| B["Staging area (index)"]
  B -->|"git commit"| C["Repository .git"]
  C --> D["Commit"]
  D --> E["Tree"]
  E --> F["Blob (content only)"]
  G["Branch ref<br/>41-byte file"] --> D
  H["HEAD"] --> G
  C --> I["Rescue: reflog, bisect, stash, reset"]
  C --> J["ML: .gitignore, DVC, Git LFS"]
```

Long time, I used Git like many people: memorize few spells. `git add .`, `git commit -m "stuff"`, `git push`. Something broke—a merge conflict I did not understand, branch somehow diverged from reality—I stared at terminal, tried Stack Overflow fixes, then deleted folder and cloned again. Not proud. Probably not alone.

Thing that broke pattern: nagging discomfort. I did not know what was happening inside. I was operating machine I could not see, and that pushed me to look. What I found surprised me: Git's internals are simple. Not easy, but simple. Few elegant ideas build everything Git does.

Git came from Linus Torvalds in 2005, built in about two weeks after Linux kernel team lost free license for previous tool and needed replacement fast. It's **distributed version control system**—every clone contains full history, not pointer to central server. ML projects, open-source libraries, production systems: all live in Git.

We use SHA hashes and internal data structures in this section. No prior knowledge needed. Build every concept from scratch. Start with how Git stores things. End with commands you run every day.

## What We'll Cover

- Snapshots, Not Diffs
- The Object Model — blobs, trees, commits, and content-addressable storage
- The Three Trees — working directory, staging area, and repository
- Refs — where branches actually live
- Merge vs. Rebase — two ways to combine work
- When Everything Goes Wrong — reflog, bisect, stash, reset
- Git for Machine Learning Teams — .gitignore, DVC, Git LFS

## Snapshots, Not Diffs

Common misconception. People think Git tracks changes, stores diffs, then replays patch history to rebuild file versions. CVS and Subversion worked that way. Git does something different.

Git takes snapshot of whole project at every commit. Not list of changes—full photo of every file at that moment.

Suppose tiny ML project has three files: `train.py`, `config.yaml`, and `data/dataset.csv`. First commit records all three. Edit only `train.py` and commit again, Git takes new snapshot—but for `config.yaml` and `data/dataset.csv`, which did not change, it does not store them again. It stores references to previous versions. Same content, same reference.

Mental model that unlocks everything: Git is photo album, not film strip. Each commit is complete photo of project at that moment. File that did not change gets pointer to old photo, not new one. Keep this model in mind. Everything else clicks.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Commit 1 and commit 2 each list train.py, config.yaml and dataset.csv. Commit 2 points to a new train.py blob but to the same config and dataset blobs as commit 1."><title>Commit 1 and commit 2 each list train.py, config.yaml and dataset.csv. Commit 2 points to a new train.py blob but to the same config and dataset blobs as commit 1.</title><desc>Each commit is a full snapshot, but unchanged files point to the same stored blob, so 6 file entries need only 4 blobs.</desc>
<defs><marker id="b0107aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0107ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="40" width="120" height="30" rx="5"/>
<text class="s" x="80" y="59.2" text-anchor="middle">commit 1</text>
<rect class="bxa" x="340" y="40" width="120" height="30" rx="5"/>
<text class="s" x="400" y="59.2" text-anchor="middle">commit 2</text>
<text class="s m" x="240" y="30" text-anchor="middle">stored blobs</text>
<rect class="bx" x="20" y="90" width="120" height="30" rx="5"/>
<text class="s mono" x="80" y="109.2" text-anchor="middle">train.py</text>
<rect class="bxw" x="340" y="90" width="120" height="30" rx="5"/>
<text class="s mono" x="400" y="109.2" text-anchor="middle">train.py</text>
<rect class="bx" x="20" y="130" width="120" height="30" rx="5"/>
<text class="s mono" x="80" y="149.2" text-anchor="middle">config.yaml</text>
<rect class="bx" x="340" y="130" width="120" height="30" rx="5"/>
<text class="s mono" x="400" y="149.2" text-anchor="middle">config.yaml</text>
<rect class="bx" x="20" y="170" width="120" height="30" rx="5"/>
<text class="s mono" x="80" y="189.2" text-anchor="middle">dataset.csv</text>
<rect class="bx" x="340" y="170" width="120" height="30" rx="5"/>
<text class="s mono" x="400" y="189.2" text-anchor="middle">dataset.csv</text>
<rect class="bxo" x="175" y="40" width="130" height="30" rx="5"/>
<text class="s" x="240" y="59.2" text-anchor="middle">train.py v2</text>
<rect class="bx" x="175" y="90" width="130" height="30" rx="5"/>
<text class="s" x="240" y="109.2" text-anchor="middle">train.py v1</text>
<rect class="bx" x="175" y="130" width="130" height="30" rx="5"/>
<text class="s" x="240" y="149.2" text-anchor="middle">config</text>
<rect class="bx" x="175" y="170" width="130" height="30" rx="5"/>
<text class="s" x="240" y="189.2" text-anchor="middle">dataset</text>
<path class="ln" d="M140,105 H173" marker-end="url(#b0107aa)"/>
<path class="ln" d="M140,145 H173" marker-end="url(#b0107aa)"/>
<path class="ln" d="M140,185 H173" marker-end="url(#b0107aa)"/>
<path class="lo" d="M340,105 L307,59" marker-end="url(#b0107ab)"/>
<path class="ln" d="M340,145 H307" marker-end="url(#b0107aa)"/>
<path class="ln" d="M340,185 H307" marker-end="url(#b0107aa)"/>
<text class="s wa" x="470" y="236" text-anchor="end">red: edited file</text>
<text class="s ok" x="20" y="236">unchanged: same blob, stored once</text>
<text class="s m" x="20" y="256">6 file entries, 4 blobs</text>
</svg>
<figcaption>Each commit is a full snapshot, but unchanged files point to the same stored blob, so 6 file entries need only 4 blobs.</figcaption>
</figure>

Full snapshots raise obvious question: how does Git avoid eating your disk alive? Object model answers that.

## The Object Model

Inside `.git/objects/`, Git stores everything as four object types: **blobs**, **trees**, **commits**, and **tags**. Understand these four. Understand Git.

### Blobs

Run `git add train.py`. Git compresses file contents and stores blob object. Blob is pure content—it does not know own filename, directory, or project context. Only bytes.

Git hashes content with **SHA-1**. Cryptographic hash function. Any input in, consistent 40-character hexadecimal string out. Hash becomes blob's address in object store. You can verify this:

```bash
echo "print('hello')" | git hash-object --stdin
```

Run that command twice on any machine. Same hash. Change one character in input and hash changes completely. This property—same content always maps to same address—is **content-addressable storage**. Reason Git never stores same content twice: two files with identical content hash to same blob. One copy. Two names.

Big surprise for me: blob does not know own filename. That blew my mind. If blob has no name, something else must handle names. Tree does that.

### Trees

**Tree** object is Git version of directory listing. It maps filenames and permissions to blob hashes, and subdirectories to other tree hashes. Run `git cat-file -p <tree-hash>`. You see something like this:

```text
git cat-file -p HEAD^{tree}

100644 blob a8c3f2e1...  config.yaml
100644 blob 4d9f7a12...  train.py
040000 tree 7b2e1c8a...  data
```

Tree gives blobs names and place in directory hierarchy. Root tree is snapshot of whole filesystem at that commit.

### Commits

**Commit** object ties everything together. It points to tree, stores author name, email, timestamp, commit message, and parent commit or commits. Look at one:

```text
git cat-file -p HEAD

tree 7b2e1c8a4d3e9f1c2b5a8d7e6f0c1a3b4d5e6f7a
parent 3a1b2c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b
author Ada Lovelace <ada@example.com> 1710000000 +0000
committer Ada Lovelace <ada@example.com> 1710000000 +0000

Add balanced sampling to training loop
```

That is commit. Small text file with four fields. Content determines hash, and hash becomes commit identity. Change message by one character and hash changes—it becomes different commit. This immutability is fundamental to Git's integrity. Every commit forms cryptographic chain back to first one—tamper with middle commit and hash changes cascade forward, making damage visible.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="A commit points to its parent commit and to a root tree. The root tree maps config.yaml and train.py to blobs a8c3f2e1 and 4d9f7a12, and data to a sub-tree."><title>A commit points to its parent commit and to a root tree. The root tree maps config.yaml and train.py to blobs a8c3f2e1 and 4d9f7a12, and data to a sub-tree.</title><desc>The commit points to a tree; the tree holds the names and points to blobs; blobs hold only bytes.</desc>
<defs><marker id="b0107ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0107bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="20" width="125" height="46" rx="5"/>
<text class="s" x="72.5" y="38.2" text-anchor="middle">parent</text>
<text class="s mono" x="72.5" y="56.2" text-anchor="middle">3a1b2c4d</text>
<rect class="bxa" x="165" y="20" width="150" height="46" rx="5"/>
<text x="240" y="38.9" text-anchor="middle">commit</text>
<text class="s m" x="240" y="56.2" text-anchor="middle">author, message</text>
<path class="ln" d="M165,43 H137" marker-end="url(#b0107ba)"/>
<rect class="bxa" x="165" y="110" width="150" height="46" rx="5"/>
<text x="240" y="128.9" text-anchor="middle">root tree</text>
<text class="s m" x="240" y="146.2" text-anchor="middle">names → hashes</text>
<path class="la" d="M240,66 V108" marker-end="url(#b0107bb)"/>
<path class="ln" d="M200,156 L87,226" marker-end="url(#b0107ba)"/>
<path class="ln" d="M240,156 V226" marker-end="url(#b0107ba)"/>
<path class="ln" d="M280,156 L393,226" marker-end="url(#b0107ba)"/>
<text class="s mono" x="132" y="190" text-anchor="end">config.yaml</text>
<text class="s mono" x="246" y="196">train.py</text>
<text class="s mono" x="352" y="190">data/</text>
<rect class="bx" x="20" y="228" width="130" height="46" rx="5"/>
<text x="85" y="246.9" text-anchor="middle">blob</text>
<text class="s mono" x="85" y="264.2" text-anchor="middle">a8c3f2e1</text>
<rect class="bx" x="175" y="228" width="130" height="46" rx="5"/>
<text x="240" y="246.9" text-anchor="middle">blob</text>
<text class="s mono" x="240" y="264.2" text-anchor="middle">4d9f7a12</text>
<rect class="bx" x="330" y="228" width="130" height="46" rx="5"/>
<text x="395" y="246.9" text-anchor="middle">tree</text>
<text class="s m" x="395" y="264.2" text-anchor="middle">for data/</text>
<path class="ln" d="M395,274 V292" marker-end="url(#b0107ba)"/>
<rect class="bx" x="330" y="294" width="130" height="28" rx="5"/>
<text class="s" x="395" y="312.2" text-anchor="middle">more blobs</text>
<text class="s m" x="10" y="300">blob: bytes only,</text>
<text class="s m" x="10" y="316">no file name</text>
<text class="s ok" x="10" y="342">id of every object = SHA-1 of its content</text>
</svg>
<figcaption>The commit points to a tree; the tree holds the names and points to blobs; blobs hold only bytes.</figcaption>
</figure>

Objects give us content-addressed snapshot store. But how do we navigate it—how do we know which commit is current, and what is branch, really?

## The Three Trees

Git manages three distinct "trees" at same time. Word "tree" is loose metaphor here—not all are literal tree data structures—but name stuck. Understand them, and `git status`, `git add`, and `git commit` stop feeling magical.

First is **working directory**: actual files on disk, files you open in editor, files you run directly. Changes here stay untracked until you tell Git about them.

Second is **staging area**, also called **index**. Draft of next commit—a prepared snapshot between working directory and permanent record. Run `git add train.py`, and current state of `train.py` moves from working directory into staging area.

Third is **repository**: committed history stored in `.git/`, chain of commit objects we just saw.

Why does staging area exist? Because you often change five files while solving problem, but only three changes belong together as coherent unit. Staging area lets you choose exactly what goes into each commit. You are not forced to commit everything at once. Powerful feature. Annoying until day it saves you.

Walk through commands with this model. Edit `train.py`: working directory differs from staging area. Run `git add train.py`: staging area differs from last commit. Run `git commit`: repository matches staging area.

```bash
git diff           # working directory vs. staging area
git diff --staged  # staging area vs. last commit
git status         # shows the state of all three trees at once
```

<figure class="dg">
<svg viewBox="0 0 500 252" role="img" aria-label="Three boxes: working directory, staging area, repository. git add moves changes from the first to the second, git commit from the second to the third. git diff compares the first two, git diff --staged the last two, git status shows all three."><title>Three boxes: working directory, staging area, repository. git add moves changes from the first to the second, git commit from the second to the third. git diff compares the first two, git diff --staged the last two, git status shows all three.</title><desc>git add and git commit move changes left to right; each diff command compares one pair of trees.</desc>
<defs><marker id="b0107ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="56" width="120" height="56" rx="5"/>
<text x="70" y="79.9" text-anchor="middle">working dir</text>
<text class="s m" x="70" y="97.2" text-anchor="middle">files on disk</text>
<rect class="bxa" x="190" y="56" width="120" height="56" rx="5"/>
<text x="250" y="79.9" text-anchor="middle">staging area</text>
<text class="s m" x="250" y="97.2" text-anchor="middle">index (draft)</text>
<rect class="bxo" x="370" y="56" width="120" height="56" rx="5"/>
<text x="430" y="79.9" text-anchor="middle">repository</text>
<text class="s m" x="430" y="97.2" text-anchor="middle">.git commits</text>
<path class="la" d="M130,84 H188" marker-end="url(#b0107ca)"/>
<path class="la" d="M310,84 H368" marker-end="url(#b0107ca)"/>
<text class="s mono ac" x="160" y="48" text-anchor="middle">git add</text>
<text class="s mono ac" x="340" y="48" text-anchor="middle">git commit</text>
<path class="ln" d="M70,134 V140 H250 V134"/>
<text class="s mono" x="160" y="156" text-anchor="middle">git diff</text>
<path class="ln" d="M250,178 V184 H430 V178"/>
<text class="s mono" x="340" y="200" text-anchor="middle">git diff --staged</text>
<path class="ln" d="M70,222 V228 H430 V222"/>
<text class="s mono" x="250" y="244" text-anchor="middle">git status: all three</text>
</svg>
<figcaption>git add and git commit move changes left to right; each diff command compares one pair of trees.</figcaption>
</figure>

If working directory is workshop, staging area is box where you pack items before shipping. You choose what goes in box. Commit ships box and seals it permanently. Once sealed, nothing changes—ever.

We know objects and three trees. But Git still needs way to track which commit is current and what branches actually are. That is refs.

## Refs — Where Branches Actually Live

**Branch** in Git is text file. Whole secret. Open `.git/refs/heads/main` in any repository and you find one line: 40-character SHA-1 hash pointing to commit.

```bash
cat .git/refs/heads/main
# a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0
```

Make new commit on `main`, and Git writes new commit hash into that file. That is branching—a file update. Branches are incredibly cheap because they are only 41 bytes on disk.

**HEAD** is another reference, stored at `.git/HEAD`. Usually it contains symbolic reference to current branch:

```bash
cat .git/HEAD
# ref: refs/heads/main
```

Switch branches with `git checkout feature` or `git switch feature`. Git updates `.git/HEAD` to point to new branch. Then commit happens. Git follows HEAD, finds current branch, and updates that branch's ref file to point to new commit. Mechanism is simple.

**Detached HEAD** happens when HEAD points directly to commit hash instead of branch name. You are looking at specific snapshot but not on named branch. Commits you make become orphaned—not reachable from any branch—unless you create new branch before leaving. First time I saw "detached HEAD state" in terminal, panic. Now I run `git switch -c new-branch-name` and move on.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Top: HEAD holds ref: refs/heads/main, main holds a commit hash, a new commit moves main forward. Bottom: detached HEAD holds a commit hash directly; a new commit made there is on no branch."><title>Top: HEAD holds ref: refs/heads/main, main holds a commit hash, a new commit moves main forward. Bottom: detached HEAD holds a commit hash directly; a new commit made there is on no branch.</title><desc>A branch is a file holding one commit hash and HEAD names the branch; when HEAD holds a hash itself, new commits belong to no branch.</desc>
<defs><marker id="b0107da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0107db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0107dc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0107dd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">On a branch</text>
<rect class="bxa" x="10" y="36" width="200" height="44" rx="5"/>
<text class="s" x="110" y="53.2" text-anchor="middle">.git/HEAD</text>
<text class="s mono" x="110" y="71.2" text-anchor="middle">ref: refs/heads/main</text>
<rect class="bxa" x="260" y="36" width="210" height="44" rx="5"/>
<text class="s mono" x="365" y="53.2" text-anchor="middle">refs/heads/main</text>
<text class="s mono" x="365" y="71.2" text-anchor="middle">a1b2c3d4… (41 bytes)</text>
<path class="la" d="M210,58 H258" marker-end="url(#b0107da)"/>
<circle class="bx" cx="140" cy="124" r="14"/>
<text class="s" x="140" y="128" text-anchor="middle">C1</text>
<circle class="bx" cx="220" cy="124" r="14"/>
<text class="s" x="220" y="128" text-anchor="middle">C2</text>
<circle class="bx" cx="300" cy="124" r="14"/>
<text class="s" x="300" y="128" text-anchor="middle">C3</text>
<circle class="bxo dash" cx="380" cy="124" r="14"/>
<text class="s" x="380" y="128" text-anchor="middle">C4</text>
<path class="ln" d="M206,124 L156,124" marker-end="url(#b0107db)"/>
<path class="ln" d="M286,124 L236,124" marker-end="url(#b0107db)"/>
<path class="ln" d="M366,124 L316,124" marker-end="url(#b0107db)"/>
<path class="la" d="M330,80 L308,108" marker-end="url(#b0107da)"/>
<path class="lo dash" d="M400,80 L390,106" marker-end="url(#b0107dc)"/>
<text class="s m" x="10" y="170">new commit: Git writes its hash into main</text>
<path class="gr" d="M10,186 H470"/>
<text class="h" x="10" y="212">Detached HEAD</text>
<rect class="bxw" x="10" y="226" width="200" height="44" rx="5"/>
<text class="s" x="110" y="243.2" text-anchor="middle">.git/HEAD</text>
<text class="s m" x="110" y="261.2" text-anchor="middle">a hash, no branch</text>
<rect class="bx" x="330" y="226" width="140" height="44" rx="5"/>
<text class="s mono" x="400" y="252.2" text-anchor="middle">main</text>
<circle class="bx" cx="140" cy="314" r="14"/>
<text class="s" x="140" y="318" text-anchor="middle">C1</text>
<circle class="bx" cx="220" cy="314" r="14"/>
<text class="s" x="220" y="318" text-anchor="middle">C2</text>
<circle class="bx" cx="300" cy="314" r="14"/>
<text class="s" x="300" y="318" text-anchor="middle">C3</text>
<path class="ln" d="M206,314 L156,314" marker-end="url(#b0107db)"/>
<path class="ln" d="M286,314 L236,314" marker-end="url(#b0107db)"/>
<path class="lw" d="M150,270 L208,300" marker-end="url(#b0107dd)"/>
<path class="ln" d="M400,270 L312,302" marker-end="url(#b0107db)"/>
<circle class="bxw dash" cx="220" cy="374" r="14"/>
<text class="s" x="220" y="378" text-anchor="middle">N</text>
<path class="lw" d="M220,360 L220,330" marker-end="url(#b0107dd)"/>
<text class="s wa" x="244" y="378">orphan if you leave</text>
<text class="s ok" x="10" y="410">fix: git switch -c new-branch-name</text>
</svg>
<figcaption>A branch is a file holding one commit hash and HEAD names the branch; when HEAD holds a hash itself, new commits belong to no branch.</figcaption>
</figure>

**Tags** work similarly. Lightweight tags are ref files in `.git/refs/tags/`—like branches, but they do not move when you commit. Annotated tags are full objects with their own hash, author, and message, pointed to by ref. Both are stable named bookmarks to specific commits—usually release versions.

## Merge vs. Rebase — Two Ways to Combine Work

You have been on feature branch for two days. Main moved forward while you worked. Now work must combine with theirs. Git gives two fundamentally different ways to do this, and difference is worth understanding.

### Fast-Forward Merge

If main has not diverged—your branch is ahead of main, but main has no new commits since branch point—Git can do **fast-forward merge**. Nothing to reconcile. Git moves main pointer forward to your latest commit. No new commit. History stays linear.

```bash
git switch main
git merge feature   # fast-forward if possible
```

### Three-Way Merge

If both branches have new commits since they diverged, Git needs **three-way merge**. It finds common ancestor, compares both branches against it, and creates new **merge commit** with two parents. If same part of same file changed on both branches, Git cannot resolve automatically. That is merge conflict, and you resolve it manually.

Result is historically accurate but visually noisy. `git log --graph` shows true branch-and-merge topology, but busy projects get hard to read.

### Rebase

**Rebase** is alternative. Instead of creating merge commit, rebase takes your feature-branch commits and replays them one by one on top of latest commit on main. Result looks like you started branch from main's current tip—linear history, no merge commit, no graph branching.

```bash
git switch feature
git rebase main     # replay feature commits on top of latest main
```

But catch exists. Replaying commits creates new commits—new parent, new hash—even if diff is identical. Old commits still exist in object store, but branch now points to new ones. If someone else pulled your feature branch and based work on old commits, they now have commits that no longer exist on any branch. Their history diverged from yours in painful way.

<figure class="dg">
<svg viewBox="0 0 480 424" role="img" aria-label="Fast-forward: main moves from B to D, no new commit. Three-way merge: a merge commit M with two parents joins main and feature. Rebase: feature commits are replayed as D' and E' after C with new hashes; old D and E stay in the store on no branch."><title>Fast-forward: main moves from B to D, no new commit. Three-way merge: a merge commit M with two parents joins main and feature. Rebase: feature commits are replayed as D' and E' after C with new hashes; old D and E stay in the store on no branch.</title><desc>Fast-forward only moves the pointer, merge adds a two-parent commit, and rebase copies your commits with new hashes.</desc>
<defs><marker id="b0107ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0107eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0107ec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">fast-forward</text>
<circle class="bx" cx="60" cy="62" r="14"/>
<text class="s" x="60" y="66" text-anchor="middle">A</text>
<circle class="bx" cx="130" cy="62" r="14"/>
<text class="s" x="130" y="66" text-anchor="middle">B</text>
<circle class="bxa" cx="200" cy="62" r="14"/>
<text class="s" x="200" y="66" text-anchor="middle">C</text>
<circle class="bxa" cx="270" cy="62" r="14"/>
<text class="s" x="270" y="66" text-anchor="middle">D</text>
<path class="ln" d="M116,62 L76,62" marker-end="url(#b0107ea)"/>
<path class="ln" d="M186,62 L146,62" marker-end="url(#b0107ea)"/>
<path class="ln" d="M256,62 L216,62" marker-end="url(#b0107ea)"/>
<text class="s m" x="130" y="40" text-anchor="middle">main</text>
<text class="s ok" x="270" y="40" text-anchor="middle">main</text>
<path class="lo dash" d="M154,36 H244" marker-end="url(#b0107eb)"/>
<text class="s ac" x="235" y="96" text-anchor="middle">feature</text>
<text class="s ok" x="300" y="66">no new commit</text>
<path class="gr" d="M10,112 H470"/>
<text class="h" x="10" y="134">three-way merge</text>
<circle class="bx" cx="60" cy="200" r="14"/>
<text class="s" x="60" y="204" text-anchor="middle">A</text>
<circle class="bx" cx="140" cy="170" r="14"/>
<text class="s" x="140" y="174" text-anchor="middle">B</text>
<circle class="bx" cx="220" cy="170" r="14"/>
<text class="s" x="220" y="174" text-anchor="middle">C</text>
<circle class="bxa" cx="140" cy="230" r="14"/>
<text class="s" x="140" y="234" text-anchor="middle">D</text>
<circle class="bxa" cx="220" cy="230" r="14"/>
<text class="s" x="220" y="234" text-anchor="middle">E</text>
<circle class="bxo" cx="310" cy="200" r="14"/>
<text class="s" x="310" y="204" text-anchor="middle">M</text>
<path class="ln" d="M127,175 L75,194" marker-end="url(#b0107ea)"/>
<path class="ln" d="M206,170 L156,170" marker-end="url(#b0107ea)"/>
<path class="ln" d="M127,225 L75,206" marker-end="url(#b0107ea)"/>
<path class="ln" d="M206,230 L156,230" marker-end="url(#b0107ea)"/>
<path class="lo" d="M297,196 L235,175" marker-end="url(#b0107eb)"/>
<path class="lo" d="M297,204 L235,225" marker-end="url(#b0107eb)"/>
<text class="s m" x="60" y="180" text-anchor="middle">ancestor</text>
<text class="s m" x="220" y="150" text-anchor="middle">main</text>
<text class="s ac" x="220" y="262" text-anchor="middle">feature</text>
<text class="s ok" x="334" y="196">merge commit</text>
<text class="s ok" x="334" y="212">2 parents</text>
<path class="gr" d="M10,276 H470"/>
<text class="h" x="10" y="298">rebase</text>
<circle class="bx" cx="60" cy="338" r="14"/>
<text class="s" x="60" y="342" text-anchor="middle">A</text>
<circle class="bx" cx="140" cy="338" r="14"/>
<text class="s" x="140" y="342" text-anchor="middle">B</text>
<circle class="bx" cx="220" cy="338" r="14"/>
<text class="s" x="220" y="342" text-anchor="middle">C</text>
<circle class="bxa" cx="300" cy="338" r="14"/>
<text class="s" x="300" y="342" text-anchor="middle">D'</text>
<circle class="bxa" cx="380" cy="338" r="14"/>
<text class="s" x="380" y="342" text-anchor="middle">E'</text>
<path class="ln" d="M126,338 L76,338" marker-end="url(#b0107ea)"/>
<path class="ln" d="M206,338 L156,338" marker-end="url(#b0107ea)"/>
<path class="la" d="M286,338 L236,338" marker-end="url(#b0107ec)"/>
<path class="la" d="M366,338 L316,338" marker-end="url(#b0107ec)"/>
<text class="s m" x="220" y="316" text-anchor="middle">main</text>
<text class="s ac" x="380" y="316" text-anchor="middle">feature</text>
<text class="s ac" x="340" y="374" text-anchor="middle">new hashes</text>
<circle class="bx dash" cx="140" cy="396" r="14"/>
<text class="s" x="140" y="400" text-anchor="middle">D</text>
<circle class="bx dash" cx="220" cy="396" r="14"/>
<text class="s" x="220" y="400" text-anchor="middle">E</text>
<path class="ln dash" d="M129,388 L73,347" marker-end="url(#b0107ea)"/>
<path class="ln dash" d="M206,396 L156,396" marker-end="url(#b0107ea)"/>
<text class="s m" x="246" y="400">old D, E: on no branch</text>
</svg>
<figcaption>Fast-forward only moves the pointer, merge adds a two-parent commit, and rebase copies your commits with new hashes.</figcaption>
</figure>

Golden rule: **never rebase commits that other people have already pulled**. Local branch you have not pushed? Rebase away. Shared branch? Do not. I rebased shared branch once while colleague was actively working on it. Team lost half day figuring out what happened and reconstructing work. Bad afternoon.

## When Everything Goes Wrong

This section earns its keep at 2 AM. Not list of commands—a set of tools that make sense once you understand why they work. They work because of object model. Commits do not get deleted; they get unreferenced. As long as something points to commit—a branch, tag, or reflog—it is recoverable.

### The Reflog — Git's Flight Recorder

Every time HEAD moves—commit, checkout, reset, rebase—Git records it in **reflog**. Run `git reflog` and you see last 90 days of HEAD movements, each with short hash and cause.

```text
git reflog

a1b2c3d HEAD@{0}: commit: Add regularization
f4e5d6c HEAD@{1}: rebase: fast-forward
9g8h7i6 HEAD@{2}: checkout: moving from main to feature
...
```

Even after hard reset seems to destroy last three commits, those commits still sit in object store. Reflog shows their hashes. You can recover them with `git checkout <hash>` and then create new branch from that point. Nothing is truly gone until Git garbage-collects it, and that takes at least two weeks by default.

### Bisect — Binary Search for Bugs

**Bisect** is one of Git's most underused superpowers. Code worked at commit A and is broken at commit Z, with 200 commits in between. Git bisect performs binary search: it checks out midpoint, you test it, tell Git good or bad, and Git cuts range in half. Repeat until exact commit that introduced bug appears. For 200 commits, that is at most 8 tests.

<figure class="dg">
<svg viewBox="0 0 490 290" role="img" aria-label="Bars shrink by half at each test: 200, 100, 50, 25, 13, 7, 4, 2, 1 commits left. After 8 tests one commit is left: the first bad one."><title>Bars shrink by half at each test: 200, 100, 50, 25, 13, 7, 4, 2, 1 commits left. After 8 tests one commit is left: the first bad one.</title><desc>Each test cuts the suspect range in half, so 200 commits need at most 8 tests.</desc>
<text class="s ok" x="90" y="22">good A</text>
<text class="s wa" x="450" y="22" text-anchor="end">bad Z</text>
<rect class="bx" x="90" y="34" width="360" height="16"/>
<text class="s m" x="10" y="47">start</text>
<text class="s" x="456" y="47">200</text>
<rect class="bxa" x="90" y="58" width="180" height="16"/>
<text class="s m" x="10" y="71">test 1</text>
<text class="s" x="276" y="71">100</text>
<rect class="bxa" x="90" y="82" width="90" height="16"/>
<text class="s m" x="10" y="95">test 2</text>
<text class="s" x="186" y="95">50</text>
<rect class="bxa" x="90" y="106" width="45" height="16"/>
<text class="s m" x="10" y="119">test 3</text>
<text class="s" x="141" y="119">25</text>
<rect class="bxa" x="90" y="130" width="23" height="16"/>
<text class="s m" x="10" y="143">test 4</text>
<text class="s" x="119" y="143">13</text>
<rect class="bxa" x="90" y="154" width="13" height="16"/>
<text class="s m" x="10" y="167">test 5</text>
<text class="s" x="109" y="167">7</text>
<rect class="bxa" x="90" y="178" width="7" height="16"/>
<text class="s m" x="10" y="191">test 6</text>
<text class="s" x="103" y="191">4</text>
<rect class="bxa" x="90" y="202" width="4" height="16"/>
<text class="s m" x="10" y="215">test 7</text>
<text class="s" x="100" y="215">2</text>
<rect class="bxo" x="90" y="226" width="4" height="16"/>
<text class="s m" x="10" y="239">test 8</text>
<text class="s" x="100" y="239">1</text>
<text class="s ok" x="118" y="239">first bad commit</text>
<text class="s" x="10" y="276">200 commits: at most 8 tests (2⁸ = 256)</text>
</svg>
<figcaption>Each test cuts the suspect range in half, so 200 commits need at most 8 tests.</figcaption>
</figure>

```bash
git bisect start
git bisect bad              # current commit is broken
git bisect good a1b2c3d     # this commit was known-good
# Git checks out the midpoint — test your code, then:
git bisect good             # or: git bisect bad
# Repeat until Git announces the first bad commit
git bisect reset            # return to where you started
```

For ML work, this is invaluable. Validation accuracy drops from 0.94 to 0.87 between last week and this week. Bisect finds exact commit that caused it—subtle data processing change, hyperparameter tweak, or normalization bug.

### Stash — A Clipboard for Work in Progress

**Stash** temporarily shelves uncommitted changes. You have been editing `train.py` when teammate asks you to look at something on different branch. You are not ready to commit. `git stash` saves changes, cleans working directory to match HEAD, and lets you switch context. `git stash pop` brings everything back.

```bash
git stash           # save changes, clean working directory
git switch main     # do other work...
git switch feature
git stash pop       # restore your changes
```

You can accumulate multiple stashes (`git stash list` shows them all) and apply specific ones with `git stash apply stash@{2}`. I treat stash as stack of temporary saves, not long-term storage strategy—if you need something permanently, commit it to branch.

### Reset — Three Flavors of Undo

**Reset** moves current branch pointer to different commit. It comes in three modes. Know which one to use, because two are recoverable and one is not.

```bash
git reset --soft HEAD~1    # undo last commit; changes stay staged
git reset --mixed HEAD~1   # undo last commit; changes unstaged (this is the default)
git reset --hard HEAD~1    # undo last commit; changes DESTROYED
```

Soft reset is most useful. Made commit with bad message? `git reset --soft HEAD~1`, fix message, recommit. Need to break big commit into smaller ones? Soft reset, re-add carefully. Mixed reset is default and fine for most cases. Hard reset needs caution—it discards working directory changes too. But even then: commit object still exists. Reflog still points to it. You can get it back within 90-day window.

<figure class="dg">
<svg viewBox="0 0 500 236" role="img" aria-label="Grid of reset modes. All three move the branch back to HEAD~1. Soft keeps the changes staged. Mixed resets staging and keeps the changes in the working directory. Hard resets both and wipes the changes."><title>Grid of reset modes. All three move the branch back to HEAD~1. Soft keeps the changes staged. Mixed resets staging and keeps the changes in the working directory. Hard resets both and wipes the changes.</title><desc>All three modes move the branch back; they differ in where your changes end up, and --hard wipes them.</desc>
<text class="s m" x="170" y="22" text-anchor="middle">branch</text>
<text class="s m" x="300" y="22" text-anchor="middle">staging</text>
<text class="s m" x="430" y="22" text-anchor="middle">working dir</text>
<text class="mono" x="10" y="57">--soft</text>
<rect class="bxa" x="110" y="34" width="120" height="36" rx="5"/>
<text class="s mono" x="170" y="56.2" text-anchor="middle">HEAD~1</text>
<rect class="bxo" x="240" y="34" width="120" height="36" rx="5"/>
<text class="s" x="300" y="56.2" text-anchor="middle">changes kept</text>
<rect class="bx" x="370" y="34" width="120" height="36" rx="5"/>
<text class="s" x="430" y="56.2" text-anchor="middle">untouched</text>
<text class="mono" x="10" y="101">--mixed</text>
<rect class="bxa" x="110" y="78" width="120" height="36" rx="5"/>
<text class="s mono" x="170" y="100.2" text-anchor="middle">HEAD~1</text>
<rect class="bx" x="240" y="78" width="120" height="36" rx="5"/>
<text class="s" x="300" y="100.2" text-anchor="middle">reset</text>
<rect class="bxo" x="370" y="78" width="120" height="36" rx="5"/>
<text class="s" x="430" y="100.2" text-anchor="middle">changes kept</text>
<text class="mono" x="10" y="145">--hard</text>
<rect class="bxa" x="110" y="122" width="120" height="36" rx="5"/>
<text class="s mono" x="170" y="144.2" text-anchor="middle">HEAD~1</text>
<rect class="bx" x="240" y="122" width="120" height="36" rx="5"/>
<text class="s" x="300" y="144.2" text-anchor="middle">reset</text>
<rect class="bxw" x="370" y="122" width="120" height="36" rx="5"/>
<text class="s" x="430" y="144.2" text-anchor="middle">wiped</text>
<text class="s m" x="10" y="180">--mixed is the default</text>
<text class="s ok" x="10" y="204">even after --hard: the commit object stays</text>
<text class="s ok" x="10" y="222">in the reflog for 90 days</text>
</svg>
<figcaption>All three modes move the branch back; they differ in where your changes end up, and --hard wipes them.</figcaption>
</figure>

Reason these rescue tools exist—the reason reflog can recover from hard reset, reason bisect can navigate hundreds of commits efficiently—is object model. Commits are immutable and content-addressed. They do not get deleted because branch stops pointing to them. Understanding internals is not academic. It changes how mistakes feel.

## Git for Machine Learning Teams

Here Git for ML projects diverges from regular software development. Core problem has two parts: code is small, text-based, and diffable. Data and model weights are huge, binary, and not meaningfully diffable. Get separation wrong and repository grows to gigabytes, cloning takes twenty minutes, and model checkpoint gets embedded in history forever.

### The .gitignore — Your First Commit

Before first line of code in new ML project, create `.gitignore`. File tells Git which files and directories to ignore completely. It affects only untracked files—if you committed something first and added it to `.gitignore` later, Git keeps tracking it. Fix that with `git rm --cached filename` to stop tracking file without deleting it from disk.

```text
# Data — never in git
data/
*.csv
*.parquet
*.json.gz

# Model artifacts
models/
*.pt
*.pth
*.pkl
*.safetensors
*.ckpt
*.onnx

# Python artifacts
__pycache__/
*.pyc
*.pyo
.venv/
venv/
*.egg-info/

# Environment and secrets
.env
.env.*
*.key

# Experiment tracking noise
wandb/
mlruns/
.ipynb_checkpoints/
*.log
```

Commit this file. Push it. Make it first thing anyone who clones repo sees.

### DVC — Git for Data and Models

**DVC (Data Version Control)** solves large-file problem for ML. Idea: Git tracks code, DVC tracks data and models. Use both together. They integrate cleanly.

```bash
dvc add data/train.csv
```

This does two things. First, it adds `data/train.csv` to `.gitignore`, so Git ignores actual file. Second, it creates `data/train.csv.dvc`—small text file containing file's hash and size, which *does* go in Git. When collaborator clones repo and runs `dvc pull`, DVC fetches actual data from remote storage (S3, GCS, Azure, SSH—DVC supports all of them). Git history stays lean. Data stays versioned.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Git holds train.py, a small train.csv.dvc file with hash and size, and .gitignore. Remote storage such as S3 or GCS holds the real train.csv. dvc push sends the file from your disk to the remote, dvc pull brings it back."><title>Git holds train.py, a small train.csv.dvc file with hash and size, and .gitignore. Remote storage such as S3 or GCS holds the real train.csv. dvc push sends the file from your disk to the remote, dvc pull brings it back.</title><desc>Git keeps only the small .dvc pointer; the real data lives in remote storage and moves with dvc push and dvc pull.</desc>
<defs><marker id="b0107ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0107hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="20" width="210" height="140" rx="5"/>
<text class="s ac" x="20" y="42">Git repo (small text)</text>
<text class="s mono" x="24" y="66">train.py</text>
<text class="s mono" x="24" y="85">train.csv.dvc</text>
<text class="s m" x="24" y="104">  hash + size</text>
<text class="s mono" x="24" y="123">.gitignore</text>
<text class="s m" x="24" y="142">  data/train.csv</text>
<rect class="bxo" x="280" y="20" width="190" height="140" rx="5"/>
<text class="s ok" x="290" y="42">remote storage</text>
<text class="s mono" x="294" y="72">train.csv</text>
<text class="s m" x="294" y="91">  real bytes</text>
<text class="s m" x="294" y="124">S3, GCS, Azure,</text>
<text class="s m" x="294" y="143">SSH</text>
<path class="ln dash" d="M126,81 H278" marker-end="url(#b0107ha)"/>
<text class="s m" x="250" y="72" text-anchor="middle">names</text>
<rect class="bx" x="130" y="214" width="220" height="56" rx="5"/>
<text class="s mono" x="240" y="237.2" text-anchor="middle">your disk: data/train.csv</text>
<text class="s m" x="240" y="255.2" text-anchor="middle">real file, Git ignores it</text>
<path class="lo" d="M330,212 L392,162" marker-end="url(#b0107hb)"/>
<path class="lo" d="M420,162 L358,240" marker-end="url(#b0107hb)"/>
<text class="s mono ok" x="404" y="204">dvc pull</text>
<text class="s mono ok" x="352" y="190" text-anchor="end">dvc push</text>
</svg>
<figcaption>Git keeps only the small .dvc pointer; the real data lives in remote storage and moves with dvc push and dvc pull.</figcaption>
</figure>

DVC also defines pipelines. `dvc.yaml` describes ML workflow as DAG of stages—preprocess, train, evaluate—each with defined inputs and outputs. Run `dvc repro` and DVC reruns only stages whose inputs changed. This is reproducibility infrastructure: given commit and data version, you can reproduce exact model that produced result.

```bash
dvc repro          # reproduce the pipeline, skipping unchanged stages
dvc push           # upload tracked data/models to remote storage
dvc pull           # download tracked data/models from remote storage
```

I once committed 2GB model checkpoint directly to Git. Not to branch—to main. Repository was ruined for everyone. Even after removing file, it lived in Git's history, and every clone pulled that 2GB forever. We had to rewrite history with `git filter-branch`, force-push everything, and make every team member re-clone. Nobody was happy. Use DVC.

### Git LFS — The Simpler Alternative

**Git LFS (Large File Storage)** is simpler alternative if you already know Git. Install LFS extension, tell it which patterns to track, and it handles rest transparently.

```bash
git lfs install
git lfs track "*.pt"       # track all .pt files with LFS
git add .gitattributes     # commit the tracking rules
git add model.pt           # now stored in LFS, not in git
git commit -m "Add model checkpoint"
```

Large files are stored on separate LFS server. Git objects contain small pointer files instead. Cloning is fast because LFS downloads only what you need. It is less powerful than DVC—no pipelines, no experiment tracking, no Python API—but if your only problem is large model files and you do not want new tooling, LFS solves it.

### Commit Messages That Matter

This sounds like soft skill. It is not. "Updated model" is commit message. "Retrain with balanced sampling — accuracy 0.92 but minority-class recall was 0.31; switched to weighted cross-entropy" is commit message. When model accuracy regresses three weeks from now and you are bisecting through 40 commits at 11 PM, difference is finding cause in five minutes or two hours.

Convention: one short summary line under 72 characters, then blank line, then as much context as you want. Include what you changed, why you changed it, and result. If you ran experiment, put key metric in message. Future you benefits. Teammates benefit. Code review gets faster.

### Branching for Experiments

Because branches are text files, they are essentially free. Pattern that works well for ML experimentation: one short-lived branch per experiment. Branch from main, change hyperparameter or preprocessing step, train, evaluate, push results to commit message or linked experiment tracker. Merge winner. Delete losers—or keep them around, since disk is cheap and history is useful.

This keeps main in known-good state. It lets multiple experiments run in parallel without clobbering changes. It makes comparison easy: two branches, two result sets, pick better one. Branches are cheap in Git—41-byte text files—so make new one for every experiment. I worked on teams where people committed directly to main. First bad experiment broke everyone's baseline. Branching habit stuck for good.

## Recall
1. Does Git store diffs or snapshots, and how does it avoid storing unchanged files again?
2. What does a blob know, and what does it not know?
3. What are the three trees, and which command moves changes between them?
4. What is a branch on disk?
5. Why must you never rebase commits that other people have already pulled?
6. Why can `git reflog` recover commits after a hard reset?
7. How does DVC keep data versioned but out of Git history?

<details><summary>Answers</summary>

1. Snapshots. A file that did not change gets a reference to the old version: same content, same hash, same blob.
2. A blob holds only the file content (bytes). It does not know its filename, directory or project. Trees give names.
3. Working directory, staging area (index), repository. `git add` moves changes into the staging area; `git commit` seals the staging area into the repository.
4. A text file (for example `.git/refs/heads/main`) with one 40-character SHA-1 hash of a commit. About 41 bytes.
5. Rebase replays commits as new commits with new hashes. Anyone who based work on the old commits now has history that no longer exists on any branch.
6. Commits are not deleted, only unreferenced. The reflog records every HEAD movement for 90 days, so it still points to them until garbage collection.
7. `dvc add` puts the file in `.gitignore` and creates a small `.dvc` file with its hash and size, which goes into Git. The real data goes to remote storage and comes back with `dvc pull`.

</details>

## Related on BackpropBytes
- None yet.
