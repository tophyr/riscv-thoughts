# What Is a Thought?

### A Theory of Compression, Thinking, and Expression

Ask any capable LLM to produce a 2000-word summary of a 50-page
document and you get something genuinely useful: the key claims,
most of the nuance, the structure of the argument. Ask the same
model to reduce that to 100 words and it will do it — but most of
the specific detail is gone, and only the headline-level points
remain. At 10 words you have a title.

This is not a limitation of any particular model. It is taken as
a property of summarization itself: aggressive compression
discards information, and you cannot meaningfully reconstruct a
document from its one-sentence summary. Nobody claims you should
be able to.

Yet the same models also demonstrate something quite different
elsewhere: the famous `king − man + woman ≈ queen` arithmetic of
token embeddings. A high-dimensional vector that stands in for a
single word carries enough structure to support meaningful
geometric operations. Relationships compose. Analogies work. The
vector isn't a summary of the word — it's a representation of the
word that you can manipulate.

What if the compression of an entire document worked that way?
What if the full text of *Romeo and Juliet* compressed not to a
summary you read, but to a vector you *manipulate* — a single
point in a high-dimensional space that still carried the play in
full, that composed with other such vectors, and that decompressed
back into nearly, or exactly, the original text on demand? And what
if `Romeo and Juliet − Renaissance Verona + 1950s New York` defined
an actual work that could be written out... or pointed you at *West
Side Story*?

That is the thesis of this project. The rest of this document
works out what a "thought" would have to be for such a system to
exist, what operations it would support, and what geometric
properties its space would need to have.

---

## The Core Claim

A thought is a compressed representation — a point in a continuous
vector space produced by a deterministic compression function over
tokens. (Strictly, a tier emits that point together with a *binding*
naming which entities fill which roles; the point is the half that
carries meaning. See "The Thought and Its Interface.")

Thinking is the composition and transformation of thought-points
within that space: analogy, inference, abstraction, planning. These
are geometric operations on vectors, not token manipulations. The
whole point of having a compressed thought space is to make such
operations meaningful and efficient.

Expression is the act of searching for a token sequence that
compresses back to a given thought — "lowering" the thought into
something a human or another system can consume. This is the job of a
*decoder*, a separate component from the one that thinks.

The compression defines what a thought means. Operations on thoughts
are thinking. The search from a thought back to tokens is expression.

---

## Compression Defines Meaning

A compressor is a learned deterministic function that maps a token
sequence to a point in a continuous vector space. Same tokens in, same
point out, always.

Because the compressor is deterministic, the compressed point IS the
definition of semantic equivalence. Two token sequences mean the same
thing if and only if they compress to the same point. Paraphrase
equivalence, cross-lingual equivalence, behavioral equivalence — they're
all the same statement: same compressed point.

Training the compressor is defining what meaning is. The loss function
is a specification of which surface variations should be collapsed and
which should be preserved:

- Cross-lingual pairs as positives: "language identity is surface form.
  Collapse it."
- Contradictions as negatives: "factual differences are content.
  Preserve them."
- Paraphrases as positives: "word choice and syntax are surface form.
  Collapse them."
- A passage against one that contradicts the fact a question asks
  about: "the specific fact this question targets is content. Preserve
  it."

The compressor doesn't encode meaning into the point. It encodes a
*criterion for semantic equivalence* — a deterministic test that any
candidate token sequence can be scored against.

---

## Not Every Point Is a Thought

If thoughts live in a continuous vector space, and composition is
geometric (adding, subtracting, interpolating), then the space
contains many points that are not thoughts in any meaningful sense.
`encode("king") − encode("king")` trivially lands at the origin.
`encode("blue") + encode("justice")` lands somewhere that isn't
"blue justice" — because there's no such compositional referent
to be. Arithmetic produces points; not every point is a referent.
(For a second reading of this same failure — the composition is
underdetermined because addition discards the binding, rather than
referentless — see "The Thought and Its Interface.")

This has to be acknowledged in the geometry. A thought space where
every point is equally a thought is a space where compositional
arithmetic cannot fail, which contradicts the intuition that some
compositions *don't mean anything*. Something has to distinguish
a valid-thought region from the rest of the space.

The choice made here, starting at the first tier (T1): valid thoughts
live near the surface of the unit ball (`||T1|| ≈ 1`); invalid inputs — a
fragment of a valid input, data that straddles two inputs, corrupted data,
degenerate compositions — collapse toward the origin (`||T1|| ≈ 0`). Magnitude is validity.
Direction is semantics. The origin is the "not-a-thought" point:
not a zero-meaning thought, but the absence of one.

This is distinct from representing *the concept of nonsense*. A
high-magnitude thought pointing in some direction might denote
"this thing I'm considering is nonsensical" — that's still a
thought, with referent and structure. The origin is different:
it's the geometric home for inputs that did not produce a
thought at all.

The two-dimensional separation — direction for what the thought
*means*, magnitude for whether there's a thought at all — gives
the space a clean handle on the failure modes of composition
without complicating the expressive structure. A composition
that pulls magnitude toward zero is announcing "this arithmetic
did not produce a coherent referent." A composition that
preserves magnitude near one is announcing "the result is as
much a thought as its inputs were." The decoder and any
downstream consumer read magnitude alongside direction and
act accordingly — decode confidently if magnitude is high,
defer or ignore if magnitude is low.

This also means that compositional arithmetic should NOT be
renormalized. Forcing every composed result back onto the unit
sphere would erase exactly the signal that tells us whether the
composition worked. Magnitude carries coherence; throwing it
away takes us back to a geometry where arithmetic is claimed to
always succeed, which it doesn't.

The philosophical payoff: no separate
"invalidity" machinery has to be bolted onto the thought-space. The
geometry itself distinguishes between thoughts and non-thoughts,
continuously and differentiably. Validity is learned alongside
meaning, from the same training data, and lives at the same
address as the thought it pertains to.

---

## The Thought and Its Interface

The core claim says a thought is a point. That is true of the part
that carries meaning, but it is not the whole of what a compressor
emits. Every tier emits a **pair**: an *essence* and a *binding*.

The essence is the thought — a vector saying what the *unit* a tier
compresses (one instruction, a chunk of them, a sentence) computes,
invariant to how its operands happen to be named. The
binding is the interface — which entities fill which roles, as
references into the surrounding context. In the RISC-V testbed the
essence is invariant to register renaming, and the binding carries
the register identities: which register feeds each operand role and
which receives each result. Its natural form is a graph between inputs
and outputs, not a list, because the order the instructions happen to be
written in is not part of what the unit computes.

The division is the one intuition already supplies. "Sorting" as a
concept does not include which array is being sorted; that belongs
to the call site, not to the idea. Two programs that sort should
land on the same point whether they sort `xs` or `ys`, in registers
or on the stack. The essence is what must
collapse; the binding is what must be kept out of it.

This is not bookkeeping — it is what makes the equivalence criterion
sharp. If operand identity leaked into the essence, two programs
computing the same function over different registers could never
compress to the same point, and "same meaning iff same point" would
be false for trivial reasons. Holding identity in a separate channel
is what lets the point mean only the meaning.

### What follows from the thought being half of a pair

- **Thought arithmetic is defined on the essence only.** Adding,
  subtracting, and interpolating are operations on the essence
  vector. There is no corresponding operation on a binding. Role
  assignments are discrete references, and changing which entity fills
  which role is a reshuffling — a permutation — which adding a vector
  cannot represent: reshuffling twice in different orders can give
  different results, and adding vectors never does. A compressor that
  must respect renaming has to build that symmetry into its structure
  rather than learn it as an offset (RISCV_DESIGN.md shows how).

- **The hierarchy carries a vector space plus a graph.** T_(n+1)
  cannot consume a bare essence; it needs the binding to know how
  the units it composes connect to one another. So what propagates
  upward at every level is a pair, and the "space of thoughts" is a
  vector space *together with* the wiring relating its points.

- **Expression inverts a pair, not a point.** Lowering a thought
  back to tokens means recovering both what was computed and what
  it was computed over — and where the essence does not pin the
  interface down, expression must *choose* one. That is not a
  defect; it is the non-determinism described in "Decompression Is
  Non-Deterministic," located precisely. A decoder handed only an
  essence is being asked which of several equally faithful
  lowerings to produce, which is why decoding is harder than
  compressing.

- **The binding is what makes composition determinate.** Two
  well-formed thoughts do not determine their combination.
  "Chocolate" is sharp and "starfish" is sharp, but together they
  could be a starfish the color of chocolate, a candy in the shape
  of a starfish, or a lewd euphemism. Nothing in either essence
  selects one. The binding does — it says how the parts connect,
  and that is what turns two ideas into one idea. This is the
  observation in "Not Every Point Is a Thought" seen from the other
  side: `blue + justice` is underdetermined not because the geometry
  fails, but because vector addition **discards the binding**. Ideas
  need context to have a determinate meaning, and the binding is
  that context made explicit.

- **Internal wiring is absorbed; the external interface is exposed.**
  Within a unit, how the parts connect to each other is *inside* the
  essence — a chunk whose second instruction consumes the first's
  output has that composition baked into the emitted vector. What
  remains in the binding is only the unit's interface to its
  siblings: what it takes from outside and what it offers back. So
  binding is not a residue sitting outside the theory; it is the
  relational structure *between* units at a level, absorbed into the
  essence as you go up and re-chosen as you come down. At the apex
  there are no siblings and no interface left to name — the essence
  alone is the whole thought, which is what makes "a thought is a
  point" exactly true where it matters most.

---

## Method vs. Cognition: Two Different Questions

Two questions get conflated whenever we discuss thought
representations, and the conflation produces a kind of
discomfort that's worth naming:

**(A) "What is a thought?"** — A question about cognition,
philosophy, perhaps neuroscience. Whatever answer we propose
is necessarily provisional and probably wrong in interesting
ways. It's the kind of question whose right answer might only
be visible from a vantage point we don't yet have.

**(B) "Can a stack of learned compressors, each built only on what
the one below emitted, turn a token sequence into a single point in a
space smooth enough to support arithmetic?"** — An engineering question with a yes/no answer.
Testable. Either the machinery works at level n+1 the way it
works at level n, or it doesn't.

These are different questions, and the work in this project is
overwhelmingly about (B). When we declare a unit definition at
some level — "a T1 thought is one RISC-V instruction; a T2
thought is a short chunk of them" — that *feels* like answering
(A), but it isn't. We're picking benchmarks for the method, not
declarations about cognition.

A cleaner frame: the unit definitions are like the test inputs
for a numerical method. To verify a sorting algorithm, you have
to pick specific sequences to sort. The choice of test sequences
doesn't constitute a definition of "what sortable means" — it's
just how you exercise the algorithm. Once you know the algorithm
works on a class of inputs, you can apply it to inputs you
didn't pick.

This implies a staged relationship between (B) and (A):

**Stage 1 — prescribed boundaries.** Pick concrete unit definitions at each level.
Test that the recursive machinery — each level compressing only
what the level below emitted, magnitude carrying validity — works
at those levels. Heavy-handed unit definitions
are appropriate here because we're benchmarking, not making
ontological claims.

**Stage 2 — loosened boundaries.** Once the machinery works under prescribed
boundaries, run experiments where the boundary signal is
weakened — train T2 with looser supervision and see what
boundaries emerge. Closer to (A), still using contrived
domains where we can verify what the system found.

**Stage 3 — natural language.** Apply the method to natural language, where
sharp boundaries don't exist a priori, and see what shape
"thoughts" the system finds without external definition.
This is the regime where (A)'s question becomes empirically
addressable through (B)'s machinery.

The order matters. You can't run the natural-language experiment
until you know the encoder is *capable* of building the right kind
of representation, and you only learn that from the prescribed-boundary
work where you control the boundaries and can verify each piece
independently.

The discomfort that comes from picking unit definitions at the
prescribed stage — the worry that we're prescribing what thoughts are —
is the right discomfort to have, but the wrong place to act on
it. It's the right thing to feel about natural-language outputs (where
the system's emergent definitions might not match human
intuition) and the wrong thing to feel about the early design
choices (where we're just exercising the algorithm).

---

## Expression Is Search

Given a thought (a compressed point), expression is the process of
finding a token sequence whose compression matches it — lowering the
thought into surface form. What is inverted is strictly a pair, so
where the point leaves the operand roles unfixed the search settles
them itself (see "The Thought and Its Interface").

This requires two components: a proposer that generates candidate token
sequences, and the compressor that scores each candidate by compressing
it and measuring proximity to the target. The sections below work
through the practical constraints on each piece.

### The Proposer Must Be Conditioned

Could we just use any off-the-shelf language model as the proposer?
No — and the reason is worth making explicit, because it drives
everything else about the decoding architecture.

An unconditioned language model generating fluent text has no idea what
thought you're trying to express. Its first-token distribution is just
the marginal distribution of sentence-starting tokens in its training
data. Searching against an unconditioned proposer is trying every
possible sentence opening and checking which ones happen to compress
near the target. At a vocabulary of 128K tokens, even the first step
is intractable.

The proposer must be informed by the target. Practically: a model with
a trained adapter that takes the compressed point and feeds it into the
model's attention as extra context (cross-attention, or a learned prefix
of vectors placed before the tokens), conditioning what it generates. The model
provides structural competence — grammar, valid syntax, vocabulary. The
adapter provides steering toward the target.

The same search-and-propose mechanism applies at every level of the
hierarchy. Lowering from T2 to T1 uses the same architecture as
lowering from T1 to T0, the tokens themselves. The only thing that changes at the bottom
level is that the final output must discretize into a finite token
vocabulary.

### Search Need Not Be Left-to-Right

Modern language models generate autoregressively: emit token one, then
token two conditioned on token one, then token three conditioned on
the previous two, and so on. When this style of model is used as the
proposer for expression search, the search inherits this left-to-right
shape, which is badly matched to what the search actually needs.

The problem: left-to-right generation starts with the least informative
tokens. "The Kingdom of Tethra..." — "The" carries zero bits about the
thought. "Tethra" carries a lot. A beam search — which keeps the best
few partial candidates at each step and extends only those — spends its
early steps on a completely flat scoring landscape where nothing
distinguishes any candidate.

Content-first generation is more natural: produce the highest-
information tokens first, then fill in gaps. This mirrors human language
production — people don't compose sentences left to right. They have key
concepts and then find syntactic structure to arrange them.

Approaches that support this:

- **Infilling / masked prediction**: generate content words, then fill
  structural tokens around them. Requires a masked LM or bidirectional
  model as the proposer, not a causal LM.
- **Iterative refinement**: start with a full sequence of mask tokens,
  predict all positions simultaneously, compress and score against
  target, replace lowest-confidence positions, repeat. Each iteration
  improves. This sidesteps "where to start" entirely.
- **Skeleton-first**: generate nouns, verbs, key modifiers; compress and
  score; then generate function words and syntax. Content words
  determine coarse compression, function words refine it.

The compressor doesn't care about generation order — it scores whatever
complete or partial sequence it's given. Only the proposer architecture
is affected by the choice of generation strategy.

### Decompression Is Non-Deterministic

The same thought decompresses to many valid token sequences. This is
correct behavior, not a flaw. The same thought SHOULD decompress
differently depending on the proposer:

- A French-conditioned proposer produces French.
- An English-conditioned proposer produces English.
- A technical-domain adapter produces jargon.
- A simplification adapter produces plain language.

All different token sequences. All compressing to the same point. All
semantically equivalent — because the compressor says so.

The proposer controls style, language, register, length. The compressor
controls fidelity. These concerns are fully separated.

### Decoder Independence (Qualified)

A natural next question: if we can swap proposers to get different
languages or styles, are the proposers themselves freely
interchangeable? Can we just bolt any off-the-shelf language model
onto a trained compressor?

Partially yes, partially no. The thought representation itself is
independent of any specific decoder, but decoders are not commodity
infrastructure. Each proposer needs a trained conditioning mechanism —
an adapter that maps from compressed space to something the frozen LM
can consume. This adapter is trained against the specific compressed
space.

The independence is: train the compressor once, train cheap conditioned
proposers per use case. The compressor verifies all of them identically.
Swapping proposers (different language, different style, different base
LM) requires training a new adapter but not retraining the compressor.

---

## Verification Is Free

Expression is non-deterministic: the same thought can produce many
different valid token sequences. That raises an obvious worry — if
decoding is a search with multiple possible outputs, how do you know
the output you got is actually faithful to the thought you meant to
express?

With a standard learned decoder — one trained end-to-end to map from
thought-vectors to tokens — that's a training problem. You need the
decoder to be faithful in general, and you can't fully verify that it
is. Every decoding is a roll of the dice with no referee.

With search-based expression against a deterministic compressor,
verification is trivially free. Compress the candidate. Check if it
matches the target. The compressor is the referee, and it's the same
function you used to define the thought in the first place.

If the candidate compresses to the same point, it is semantically
equivalent by definition — because the compressor IS the definition of
semantic equivalence. There is no separate ground truth to check against.

The system has a clean three-way separation:

- **Compression is deterministic.** Same tokens → same point, always.
  This is the ground truth. This is what you train.
- **Expression is non-deterministic.** Same thought → many valid token
  sequences. The proposer controls variation. This is the search.
- **Verification is deterministic.** Compress the candidate, check the
  distance. Pass or fail.

The compressor is simultaneously the representation, the training
objective, and the verification oracle. The proposer is a practical
necessity for expression — it must be conditioned on the target and
its adapter must be trained — but its errors are caught by the
compressor. The proposer is allowed to be imperfect because the
compressor backstops it.

---

## The Hierarchy Is Search Acceleration

The naïve form of expression-as-search has a serious problem: for any
non-trivial thought, the space of candidate token sequences is
astronomical, and scoring a partial candidate against the final
compressor target is mostly uninformative until the sequence is nearly
complete. A search that can't prune candidates early has to explore
exponentially many branches. Single-level compression makes expression
theoretically sound but practically intractable.

The fix is to stack compressors. T0 tokens compress to T1 concept-level
representations. T1 representations compress to T2 proposition-level
representations. And so on up through however many levels the problem
demands. The levels need not share a vector space — each can have its
own dimensionality, sized to the complexity of relationships at that
level. What passes upward at each level is the full pair, not a bare
point: T_(n+1) composes the units below it and needs their bindings to
know how they connect (see "The Thought and Its Interface").

Multi-level compression, viewed this way, is not a theory of
abstraction. It is a multi-resolution scoring function that makes the
expression search tractable by providing cheap coarse checks before
the expensive fine checks.

### The Compressed Space Is Continuous; Valid Lowerings Are Discrete

Before getting to the coarse-to-fine mechanics, one subtlety about the
levels themselves: at every level, the compressed representation lives
in a continuous vector space, but the valid token sequences that can
be lowered to are discrete points in that space. You can nudge a
compressed point by an epsilon in any direction, but there may be no
valid token sequence that compresses to exactly that new point.

This mismatch is not a problem — it is the correct framing for
decoding. The decoder's job is not to perfectly invert the compression.
It is to find the **nearest valid point** in the discrete set of
lowerable sequences. The compressor scores candidates; the decoder
proposes them; validity constraints (grammar in natural language,
instruction-set rules in machine code) filter the proposals.

This is the same constraint at every level. Natural language tokens must
form grammatical sentences. Instructions must name a real operation, real
registers and constants in range. Instruction sequences must be
well-formed programs. The valid lowerings are always a discrete
subset of the continuous space, and the decoder always searches for the
nearest one.

During expression (the search), the hierarchy provides coarse-to-fine
guidance:

- Early in the search: score against the highest (coarsest) compression
  level. "Am I in roughly the right semantic region?" Cheap to check,
  prunes wildly wrong candidates immediately.
- Midway: score against intermediate levels. "Am I capturing the right
  propositional structure?" Refines the search within the correct coarse
  region.
- Near completion: score against the finest compression level. "Am I
  preserving the specific factual details?" Final verification.

Without the hierarchy, the search must score every partial candidate
against one monolithic target. The scoring signal is weak for short
partial sequences (not enough tokens to meaningfully compress) and only
becomes informative near the end — by which point the search has wasted
most of its budget exploring unprunable branches.

With the hierarchy, bad candidates are pruned early at coarse resolution,
and the search budget is concentrated on candidates that are already in
the right ballpark. Each level of compression is a checkpoint that the
search must pass through.

### Level-Specific Dimensionality

Because levels need not share a space, each level's dimensionality is a
free parameter sized to the complexity of relationships at that level.
Token-level relationships might need 512 dimensions. Proposition-level
relationships might need 256. Argument-level might need 128.

Dimensionality could decrease with abstraction — higher levels represent
less detail, so they need fewer axes to distinguish the relationships
that matter at that granularity.

The right dimensionality per level is the one that produces the smoothest,
most informative scoring gradient for the search at that level. Too low
and many different inputs score identically — the search has no guidance.
Too high and the space is so empty that everything scores well — the
search has no discrimination.

---

## What Makes Thinking and Expression Possible: Geometric Properties

The geometric properties of the compressed representation are not
aesthetic preferences. They are what make operations on thought-points
meaningful (thinking) and what make the token search converge
(expression).

**Smoothness.** The compressor must be smooth — similar inputs produce
similar outputs. For thinking: a small perturbation of a thought should
produce a neighboring thought, not a semantically unrelated one. For
expression: if the scoring landscape has sharp discontinuities, the
search cannot use gradients to navigate. Without smoothness, the space
supports neither meaningful vector operations nor convergent search.

**Factored structure.** If independent aspects of meaning (entities,
relations, quantities, temporal structure) are encoded on independent
axes, both thought operations and expression search decompose into
sub-problems. Adjusting the quantity of a thought shouldn't scramble its
entities. The expression search can make independent progress on
independent aspects of meaning.

**Interpolation coherence.** Points between two valid compressed
representations should correspond to semantically intermediate content.
For thinking: analogies and interpolations work — (king − man + woman)
lands near (queen). For expression: the scoring landscape has no
discontinuous jumps between valid regions; the search can move smoothly
from one valid solution toward another.

These properties are not nice-to-haves for publication. They are
necessary conditions for both thought operations to be meaningful and
for expression search to converge in tractable time. A rough, entangled,
discontinuous compression produces a space where thinking is arbitrary
and search requires exponential beam width. A smooth, factored,
interpolable compression produces a space where thinking is coherent and
expression is tractable.

Training the compressor to have these properties is defining both what
meaningful thought-operations look like AND training it to be
efficiently invertible by search. The geometric quality of the
compressed space IS the computational viability of thinking and
expression.

---

## What To Build First

The framework above divides cleanly into two layers: the compressor
(which defines meaning and provides a verification oracle) and the
decoding stack (proposers, adapters, search strategies). The split
suggests a research priority.

The compressor is the novel claim and the load-bearing component. If
the compressed space doesn't have the right geometry, no amount of
decoder cleverness will rescue it. If it does, any competent decoder
can exploit it. So the first thing to validate is the compressor
itself — and that can be done without generating a single token:

- **Contradiction discrimination**: does the compressed point tell
  apart two passages that disagree on a fact?
- **Cross-lingual retrieval**: do translations compress to the same
  point?
- **Geometric properties**: interpolation coherence, analogy arithmetic,
  factored structure.

These are measurements on the compressed space itself. They do not
require a working proposer, a trained adapter, or any token generation.

Solve the compressor. Prove the geometry. The decoder is a problem for
later, solvable with whatever models and compute exist at that time. The
compressor and its geometry are what need to happen now.

---

## Alignment With Human Cognition

The search-based expression pattern aligns with how humans experience
language production and comprehension. This is a structural analogy, not
a neuroscientific claim. Each example below is about expression —
getting a thought out — not about thinking itself.

**"How do I say this?"** — The defining question of language production.
The thought exists. The search for a token sequence that faithfully
compresses to it has not yet converged. Deliberate word choice IS the
search. This IS expression.

**"It's on the tip of my tongue."** — The thought is located. Its
relationships are felt — near this, relates to that. The proposer is
generating candidates, none have scored well enough yet. You can
describe the neighborhood without finding the word.

**"That's not quite what I mean."** — Someone else's token sequence,
compressed through your own compressor, lands near but not at your
target. The error signal is geometric — you feel the direction of
discrepancy. "More like X than Y" provides a gradient direction.

**"I understand it but I can't explain it."** — The thought exists. You
can score others' attempts. But your proposer — your vocabulary, your
fluency in the relevant domain — doesn't cover that region well enough
to generate candidates that score. Someone with different expertise
expresses the same thought easily. Different proposer, same thought,
different search success.

**"I know what I want to say but I can't say it simply."** — The search
finds candidates that are too long. You want a shorter sequence that
compresses to the same point. Length-penalized search. Harder because
shorter sequences carry less information, so fewer land in any given
region. Conciseness is a compression achievement.

**Translation.** A bilingual person has a thought and runs two
independent searches — one with a French proposer, one with English —
against the same target. "Untranslatable" words aren't untranslatable
thoughts. They're regions where one language's token distribution
provides good coverage and another's doesn't.

**Writing is iterative.** A first draft is low-beam-width search — fast,
greedy, approximately right. Editing is re-scoring against the target
thought, finding segments where compression diverges, re-searching
locally. "This paragraph doesn't say what I want" is a compression
verification failure on a subsequence.

---

## Summary

A thought is a compressed representation — a point produced by a
deterministic compressor over tokens. Its meaning is defined by
the compressor: two token sequences mean the same thing if and only
if they compress to the same point.

What a tier emits is a *pair*: the essence — the thought, the point
above — and the binding, the interface saying which entities fill
which roles. The essence is what the rest of this document is about.
The binding is what keeps operand identity out of it, and what makes
the combination of two thoughts determinate rather than ambiguous.
At the apex of a hierarchy there is no interface left to name, and
the essence alone is the whole thought.

Thinking is what happens to thoughts in the compressed space:
composition, transformation, analogy, inference. These are geometric
operations on vectors. Having a thought space with the right geometry
is what makes thinking possible in the first place.

Expression is search: given a thought, find tokens that lower it into
surface form. A conditioned proposer generates candidates; the
compressor verifies them. The search is non-deterministic; the
verification is exact.

The hierarchy accelerates expression from intractable to feasible by
providing multi-resolution scoring. Geometric properties of the
compressed space — smoothness, factored structure, interpolation
coherence — are what enable both meaningful thought operations and
convergent expression search. They are computational properties of the
problem, not aesthetic properties of the representation.

Training the compressor is defining what meaning is. Operations on
thought-points are thinking. Finding tokens that recompress to a thought
is expression. Verification is free.

---

## Related Work: Next-Concept Modeling

Next-Concept Modeling (NCM; Kumbong, Khare et al., Stanford Hazy Research,
arXiv:2610.14162, 2026) is the nearest published system to the expression
half of this framework. A multiscale residual vector-quantized autoencoder
(a network that encodes its input as a stack of discrete codes, each level
refining the one above) turns a text sequence into a hierarchy of code levels, from one code
for the whole sequence up to one code per token; a transformer then generates
the levels coarse to fine, predicting every code within a level in parallel.
The autoencoder is frozen before the generator trains on its codes.

What it realizes of this framework:

- **Expression that is not left-to-right.** NCM's generation fixes the gist
  first and fills in content afterward — the skeleton-first proposer of
  "Search Need Not Be Left-to-Right", working at roughly 100M parameters.
- **The hierarchy as multi-resolution structure, not abstraction.** The paper
  defines "concept" as only the information the coarse levels carry, the
  stance taken in "The Hierarchy Is Search Acceleration".
- **A lower stage frozen before the upper stage trains on its emission** —
  the discipline that each tier is built only from what the tier below
  emitted.

What it lacks, and why it is not a thought-compressor in this document's sense:

- **No equivalence.** The autoencoder is trained to reconstruct tokens, which
  rewards keeping paraphrases apart. Nothing in NCM asks whether two sequences
  with the same meaning share codes.
- **No validity.** Every combination of codes decodes to something; a partial
  hierarchy decodes to degenerate text with no signal that it is not yet a
  thought. There is no counterpart to magnitude-as-validity.
- **No verification.** Candidates are selected by agreement among samples
  (minimum Bayes risk decoding: the candidate the others most resemble),
  never by re-encoding a candidate and comparing
  it to the target. The encoder that would make verification free exists and
  is not used for it.
- **No binding problem.** The levels add up position by position on a fixed
  grid of token positions, so position is the binding and composition by vector sum
  works. Any domain where the entities a unit ranges over can be renamed needs
  the explicit binding channel of "The Thought and Its Interface".

The consequence for this project: NCM's generator is a candidate proposer
shape for the decoding stack, to be paired with the verifier it omits. It
bears on nothing in the compressor itself.
