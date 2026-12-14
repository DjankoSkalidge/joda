[Docs](../README.md) › Sorting Boxes

# Sorting Boxes

Sometimes you want a model to tell apart kinds of one thing: white balls from orange ones, left
hands from right ones. You don't need to annotate again for that. Give the Label an **Attribute**,
a question with a few answers (**Choices**), and sort the Boxes you already have, one at a time.

## Add an Attribute

Open the **Annotations** panel and click **+ Add Attribute**.

![The Add Attribute dialog](../images/dialog-add-attribute.webp)

- **Label**: whose Boxes the Attribute describes.
- **Attribute**: the question, such as `colour`.
- **Choices**: the answers, 2 to 6 of them, such as `white` and `orange`. Keys 1 to 6 pick them
  while sorting.

**Add and start sorting** adds it and opens the first Box. **Add** only adds it.

A Label can have several Attributes, such as a hand's `orientation` (left, right) and `age` (baby,
kid, adult). Each is sorted on its own.

## Sort

![Sorting Boxes](../images/sort-boxes-view.webp)

Each Box is shown twice: on its whole picture, and up close. Press its Choice's number, or click
the Choice. **Skip** leaves a Box for later, **Back** goes to the one before, and **Delete Box**
removes a Box that should not be there at all.

Every answer is saved at once, so you can stop whenever you like. To carry on, click **Sort Boxes**
on the Dashboard: it loops around the Annotations hexagon while Boxes are left to sort.

![The Sort Boxes dialog](../images/dialog-sort-boxes.webp)

Sorting works on a phone or tablet too: switch on **Sort on a phone or tablet** and scan the QR
code, as for [annotating](annotating.md#on-a-phone-or-tablet).

## See and change Attributes

The Annotations panel shows each Attribute under its Label, with how many Boxes have each Choice
and how many are still unset.

![An Attribute in the Annotations panel](../images/annotations-attribute.webp)

**Edit** next to it lets you rename the Attribute or a Choice, add a Choice, remove one, or delete
the Attribute. Removing a Choice or deleting the Attribute takes those answers off the Boxes, so
the Dashboard says how many Boxes it affects and asks first.

Boxes you draw later start unset. Annotating keeps a Box's answers when you move or resize it.

## Train on the Choices

In the **New Training run** dialog, under **Advanced** › **Classes**, each Label with Attributes has
a menu:

- **as ball**: one class, as before.
- **by colour**: one class per Choice, so the model learns `ball_white` and `ball_orange` instead
  of `ball`. Every Box of the Label must be sorted first.
- **custom classes…**: build your own classes from the Choices, such as `baby` and `kid` together
  as `young`. The table shows how many Boxes each class gets, and lists any Box that fits none.

See [Training](training.md).
