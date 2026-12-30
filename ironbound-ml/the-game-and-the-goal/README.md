# Ironbound ML, part 0: the game and the goal

Ironbound is a game we made at Secret Level, the studio I co-founded in 2018. It's a 1v1 card RPG, each player brings
a hero, a deck and a set of items and you fight it out in turns. I worked on gameplay and networking back then, and
today I am the one keeping the servers running. Over half a million people played it on mobile and Steam.

This project started in September 2026 with a simulator. The plan was to evaluate builds and changes to the scoring functions of the game's native AI,
and to have data for balance decisions.

The simulator plays the native AI against itself. It is a depth-first search. On its turn it tries sequences of actions, up to 12
deep, until it has tried them all or runs out of thinking time. It doesn't run them through the real rules, it works on a
simplified copy of the position. Cards and items have their own functions that say what they do to that copy, and some have
another one that says when they are worth trying at all.

Then a state eval scores where the sequence ends. The base is simple: 10 points for every HP of damage or healing, 5 for
every point of damage over time, minus 100 for every action point it gained and didn't spend, 1,000 if it thinks the plan
wins. On top of that come the rules per class and for synergies. For example, a card that stops you from dying is worth 1,000 when it
is about to die, and minus 100 when it isn't.

The scoring parameters and weights are based on our intuition and the synergies we see. That also hardcodes good play to our vision of
the game, and new ways to play can't emerge from it. If there is a strategy we didn't think of, no rule points at it and the search walks past it. It never looks
past its own turn, so setting something up for later is only worth what we guessed it is worth. And somebody has to keep all of
it up to date by hand.

We planned to write the scoring functions we need, run the stats in the simulator before and after, and have a proper data driven eval for every change.

The simulator refactor worked better than expected, so naturally, the next step was to build Skynet.

The neural network gets none of those rules. It is told if it won or lost and it has to find
out the rest.

The goal I wrote down on 8 October was an agent that drafts a build and plays it well in every matchup. On 21 October it
became this:

> an agent that can play the game as good as possible (beating human players, stock ai etc). This needs to be an
> iterative model that can keep learning from its own games therefore constantly progressing.

So the goal is superhuman play, and I am not there yet. The main training machine is a desktop with an RTX 5080 and an 8 core
Ryzen, with two MacBooks, an M4 Pro and an M2, as auxiliary workers. They are part of my local setup of 5 machines.

The agent learns by playing, mostly against itself and past versions of itself, with reinforcement learning. This
series is mostly about the playing half. Builds come back in later parts.

## Why this is a hard game for RL

First I researched how this was done before. This is what I asked:

> Ironbound is a simple game, [...] essentially simpler than many much more complex games out there. I
> know the OpenAI team had a brilliant Dota agent that played a whole team, we had StarCraft and SC2 agents that ended
> up beating top human players. What was their approach and solution, could we use the same techniques given our hardware?

All of them used reinforcement learning (RL) and self-play, each in a different way, and by now I have tried something from each:

- **OpenAI Five** beat OG, the Dota 2 world champions, in 2019. It learned with PPO, playing against itself. This is what I use.
- **AlphaStar** won 10 of 11 games against two StarCraft 2 pros. It started from replays of human games, then trained in a league of its own versions. I have a
  league of older versions too. In November I also started a training round from human games, and it gained more than any of the nine rounds after it. It also had a new encoder, more about that below.
- **AlphaZero** learned chess and Go from self-play with a search on top, and the network learns from what the search finds. The search part works for me, the
  learning part doesn't yet.

The difference is the hardware. The 2018 version of the Dota bot trained on 256 GPUs and 128,000 CPU cores and played 180 years of games against itself every day. My
training runs on one GPU and 8 cores.

I still think Ironbound is simpler than Dota. These are the parts that make it hard to learn:

- **Hidden information.** The network sees its own hand (up to 7 cards) and both players' equipped items, but not the opponent's hand.
  AlphaZero's tree search needs the full state of the game, so it can't be copied as it is. Mine deals the hidden cards at random, many times, and searches over those games. What the opponent played in earlier turns
  says something about their hand, and that is why I tried a network with memory.
- **Randomness.** Draws, mulligans, damage, crits, parries and evades are random rolls. That adds variance to the
  returns. In November I averaged the policy gradient of one version over 6.7M decisions and still couldn't tell it from zero, so it was very
  noisy, very small, or both.
- **Size.** Five heroes, so 25 hero against hero matchups, and about 730 items across weapons, off hands and
  trinkets. Every build is different.
- **One reward.** 1 for a win, 0 for a draw and -1 for a loss, at the end of the game. A typical game is 14 or 15 rounds and
  about 44 decisions for each player.

A decision is one action: use an item, play a card from your hand, or end the turn. Where the native AI plans a whole
turn of up to 12 actions and scores it, the agent picks one action at a time.

There is no reward shaping. If I add a reward for damage, healing or cards played, the policy optimizes for that sum and not only for winning,
and it inherits the value of a move from what we think is good play instead of discovering it. Some shaping is safe, Ng, Harada and Russell
proved in 1999 that a potential-based reward doesn't change the optimal policy, but the potential is still something we would write by hand.
The price of a sparse reward is credit assignment: one number at the end has to be spread over about 44 decisions.

![One game as 44 decisions, only the last one has a reward](figures/one-reward.png)

## PPO

PPO is Proximal Policy Optimization, published by OpenAI in 2017. The network has two outputs. The policy gives a probability to every
legal move, and the value predicts the result of the game from this position, between -1 and 1. Training repeats three steps:

1. **Play.** The current network plays a batch of games, 32,768 decisions in my default setup. It picks moves at random, weighted by
   their probabilities, so it also tries moves it doesn't like much.
2. **Compare.** Every move gets an advantage, how much better things went than the value predicted. If the value said 0.2 and the
   game was won, the moves in it get a positive one.
3. **Update.** Moves with a positive advantage get more likely, the others less likely. The value is trained to predict the results better. Then the
   batch is thrown away, because the next one has to come from the updated network.

"Proximal" is about step 3. I go over the same batch 4 times, and without a limit the network could change so much that the
batch says nothing about how it plays now. So PPO looks at the ratio between the new and the old probability of a move, and clips it at 20%:

```python
ratio = (new_logprob - old_logprob).exp()
clipped = ratio.clamp(0.8, 1.2)
gain = torch.min(ratio * advantage, clipped * advantage)
loss = -gain.mean()
```

Past 20% there is nothing more to gain from pushing that move further, so the update stops pushing.

![The gain from changing the probability of a move goes flat at 20%](figures/ppo-clip.png)

How far ahead step 2 looks is a setting called lambda. Near 1, a move is judged mostly by how the game ended. At 0, it is judged by what the
value predicts one decision later. I trained near 1 until December, and going to 0 is what got the training moving again.

## The three networks so far

![The three networks: Deep Sets, Deep Sets with an LSTM, and a transformer with a GRU](figures/three-networks.png)

**Deep Sets, October.** Every card, item and effect goes through a small network, the results are averaged into a summary of the
board, and every legal move gets a score. It is small and quick to run. It has no memory, and because of how the score is built
your health can't change which card it likes best: the score is a card part plus a board part, and the board part is the same number for every card.

There's a [3D version](https://amarcu.github.io/ironbound-ml/first-network-3d/) of this one. You can go through it from what it sees on the board to the card it plays, and then how it learns from the result.

**Deep Sets with an LSTM, November.** The same network with a memory of the earlier turns. The scoring didn't change, so it has
the same limit.

**A transformer with a GRU, from the end of November.** Cards, items and effects can look at each other before a move is scored,
and the score comes from a small network instead of a sum. During training a second network, one that is allowed to see the
opponent's hand, judges the positions. This is the one I train now.

## What the network sees

The first network stopped learning pretty fast. By early November every new version was barely better than the one before, so I reviewed what the encoder gives it, 988 numbers for a
position. The main issue was that I was encoding the items and the cards, but not what their effects do. A ton of things were missing:

- **What an effect does.** It had a hashed name, a value and how long the effect lasts. The rest had to be learned from wins and losses. I also gave every effect an id,
  and that turned out to be the game's running counter, so the same effect could get a different one every time.
- **Some of the stats.** Three of them were always 0, because the encoder read fields that don't exist.
- **The opponent's hero and perk.**

Most of the game is in how items and cards interact, and that happens through the effects. The network was pretty much blind to it.

So I built a database from the game's code, with the effects of all the cards and our perk system: what each one does, if it can be dispelled, if it stacks and what it replaces. I
added that to the encoder, and a position is now 4,235 numbers. The effects of the items came later, with the transformer.

After that the network started learning again.

## Teaching it from a search

With a search on top, the network plays better. AlphaZero goes one step further and trains the network on the moves the search found, so the next search starts from
a better network. I tried that seven times and haven't made it work yet.

In the last of those I pushed one network as hard as I could. In the games it trained on it learned 98% of the moves the search had changed, and in new games 32%. It
has enough room to store them, it just memorizes them.

This was one of the reasons I added the LSTM, and later moved to the transformer. The transformer memorizes too, the 98% is from that one.

## The loop

![Champion, training, eval, gate, and back to the champion if it passes](figures/loop.png)

A round usually starts from a copy of the champion and trains with PPO for 150M decisions. It plays against itself, older versions and a small share of
the native AI. Training only against itself can go in circles, it beats the last version and forgets how to beat the one before, so the
older ones stay in.

Then it plays the eval and the gate. If it passes, it is the new champion, the next round starts from it and later rounds also train against
it. Two rounds didn't start from the champion: round 1 started from a network trained on human games, and the transformer in round 11 was a new
network that couldn't start from the old one's weights.

## Evals and gates

Every version plays the same eval, and the gate decides if it replaces the champion. The rules for the gate are written down before the run.

**The eval.** 4,000 deals against the native AI at its normal strength. A deal is two heroes with their builds and a seed. All 25
matchups are in there equally, with strong and ordinary builds. Every deal is played 4 times, so my network gets both builds from both seats, and a
version can't score well only because it got the better build. At 50% it plays those builds as well as the native AI does.

![Every version against the native AI on the same 4,000 deals, from 43% to 73%](figures/version-scores.png)

v3 is the network from the second day. It did better than the native AI in all 25 matchups, but that test had one build per hero, the same ones it
trained with. On these deals the builds are different every time and it won 43%, so it was worse than the native AI. For v5 I trained with 15 builds per
hero and 120 million more decisions, and it won 61%.

In many deals the better build wins no matter who plays it, and the deal ends 2-2. For the current champion that is 41% of the deals, and
each of them counts as 50%. It wins more games than the native AI in 58% of them, and fewer in 0.7%. The version I had at the start of
November won fewer in 6.7%.

![How the 4,000 deals end, in early November and now](figures/deal-results.png)

**The gate.** The score against the native AI doesn't pick the champion. I also train against that AI, so a version can overfit to it
without getting better at the game. I only use it to catch versions that got worse.

For the gate, the new version and the champion play the same deals, up to 120,000, against three older networks that training never plays against (two in round 1). The deals
are drawn after the new version is finished. Then I compare the two deal by deal:

- **Better, with the whole error bar above 0:** it becomes the champion, and the next round usually trains from it.
- **The error bar covers 0:** the champion stays. If it happens twice in a row, training stops and I decide what to do.
- **Worse:** the champion stays and training stops.
- **Better, but it lost too much somewhere:** also a stop. I check every hero, every kind of build, the native AI, and deals from real games, where
  the network takes the player's seat against the native AI.

If the result is already clear after a third of the deals, it stops there. The new version also plays against itself, the same seeds from both sides, and has to get exactly 50%. Otherwise something is wrong with the test and the result doesn't count.

**The champions.** 11 of the 13 rounds since November made a new one.

![The gain of every round over the champion of that day, 11 of 13 passed](figures/gate-rounds.png)

Round 1 started from a network that had learned to copy human games, and had the new encoder. Round 2 was the first one with the LSTM and it got worse. The training log points at the
settings I restarted for that round, not at the memory. After that the gains got smaller, down to 0.02 in round 9. Round 11 is the
transformer, trained from zero, round 12 is the same network after I changed lambda, and round 13 is 100 million more decisions of that.

**The litmus test.** We also use games from real players, the ones they played against the native AI. The network gets the player's seat, with the same build and the same deal, and
plays the game its own way. I never train on the games of these players.

The players won 85% of those games and the current champion wins 89%. The first transformer was at 87%.

It doesn't mean that it beats them one on one, the opponent is still the native AI. But these are builds that players came up with, so it's a good check that it can play more than what I give it in
training.

## What this series is

There is a part for each of the three networks and one for the simulator, and between them the problems I hit on the way: a turn order bug in
the training data, the encoder, teaching the network from a search (it failed seven times), the gates in detail, the stalls in
November and December, and the one number that got it learning again.

It beats the native AI and its own older versions, though not every version was a step up. I tested it with the top players from our closed beta and the feedback was good.
It is not superhuman yet. In early
December the newest model scored higher than the one before it, and in the replays I still saw it make the plays I had flagged
in the older one. Part 11 is about that.

I'll keep iterating on it, because it's fun, the game always changes and I want to see where this can go.

I'll write about the transformer next.

## Further reading

If you only read one, take the Spinning Up page, it explains PPO with the math and the code next to each other.

- [Proximal Policy Optimization, Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html), OpenAI. The easiest way into PPO.
- [Intro to Policy Optimization, Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html), OpenAI. Where the policy gradient comes from, step by step, with a small example in code.
- [Pong from Pixels](https://karpathy.github.io/2016/05/31/rl/), Andrej Karpathy, 2016. The same idea with one small network and one game, and why a good move in a lost game gets punished too.
- [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/), Lilian Weng, 2018. The math for most of the methods in one place, PPO too.
- [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162), McCandlish et al., 2018. The gradient noise scale, what I used to check if 6.7M decisions were enough.
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/), Huang et al. For when you write your own, most of the details are not in the paper.
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), Schulman et al., 2017. The paper.
- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), Schulman et al., 2015. Where lambda comes from.
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), Sutton and Barto. The book, free on their site.
- [Policy invariance under reward transformations](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf), Ng, Harada and Russell, 1999. Which extra rewards you can add without changing what the best play is.
- [Dota 2 with Large Scale Deep Reinforcement Learning](https://arxiv.org/abs/1912.06680), OpenAI, 2019. OpenAI Five, also PPO.
- [AlphaStar](https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/), DeepMind, 2019. Human replays first, then a league.
- [Mastering Chess and Shogi by Self-Play](https://arxiv.org/abs/1712.01815), Silver et al., 2017. AlphaZero, self-play with a search.
- [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560), Henderson et al., 2017. How much results change with only a different seed.
- [Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), Agarwal et al., 2021. Error bars when you can only afford a few runs.
