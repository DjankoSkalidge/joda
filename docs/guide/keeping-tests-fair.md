[Docs](../README.md) › Keeping the tests fair

# Keeping the tests fair

A model's score only means something if it was measured on pictures the model never learned from.
joda takes care of that for you with the **Test reserve**.

## The Test reserve

The first time you save a picture while annotating, joda decides once and for all whether it goes
into the Test reserve. About 1 in 10 is reserved, along with the same share of Background
pictures. No Training run ever learns from a reserved picture; every run is scored on them.

So two runs trained weeks apart are scored on the same pictures, and their scores can be compared
directly. As you annotate more, the reserve grows with the Pool.

The Pool panel shows how many pictures are reserved:

![The Pool panel](../images/pool-panel.webp)

## Test older runs again

Because the reserve grows, a run from last month was scored on fewer pictures than a run from
today. The Dashboard notices: such a run's fold-out in the Models panel says it was tested on an
older Test reserve, with a button **Test on the current Test reserve**. **Compare runs** does the
same for every run that is behind. The run is scored again on today's reserve, and its earlier
scores are kept too.

## When to reshuffle

Every time you inspect the Test reserve and fix its Boxes, you learn a little more about those
exact pictures, and you start to steer your models toward them without meaning to. After many
rounds of that, the scores flatter your models.

**Reshuffle Test reserve**, in the Pool panel, draws a fresh reserve from the annotated pictures
that are not reserved now. The old reserve goes back to training.

![Reshuffling the Test reserve](../images/dialog-reshuffle.webp)

It also lets you change how big the reserve is. Before anything changes, it shows how many pictures
move in and out, and asks.

After a reshuffle, runs trained before it can no longer be tested, because some of today's test
pictures were in their training. Their own scores are kept, and they can still be inspected. Train
a new run to compare from there.

Reshuffle rarely: once the reserve feels worn out, not after every fix.
