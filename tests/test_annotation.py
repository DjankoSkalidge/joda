import pytest
from conftest import make_image
from PIL import Image

from jdas.box import Box
from jdas.pool import Pool
from jdas.annotation import AnnotationSession


def start(tmp_path, names, labels=("cat", "dog"), redo=None):
    for name in names:
        if not (tmp_path / name).exists():
            make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=list(labels))
    return AnnotationSession(pool, pool.queue(redo=redo))


def test_save_next_stores_drawn_boxes_and_moves_on(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])
    assert session.image_name == "a.jpg"
    assert session.position == (1, 2)

    session.add_box(0.1, 0.2, 0.5, 0.4)
    session.save_next()

    assert session.image_name == "b.jpg"
    assert session.position == (2, 2)
    assert session.boxes == []
    assert Pool.open(tmp_path).annotation("a.jpg") == [Box("cat", 0.3, 0.3, 0.4, 0.2)]


def test_session_is_done_after_the_last_image(tmp_path):
    session = start(tmp_path, ["a.jpg"])

    session.save_next()

    assert session.done
    assert session.image_name is None


def test_first_label_is_preselected_and_selection_sticks_across_images(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])
    assert session.label == "cat"

    session.select_label("dog")
    session.save_next()
    session.add_box(0.0, 0.0, 0.5, 0.5)

    assert session.boxes[0].label == "dog"


def test_label_shortcut_selects_by_one_based_number(tmp_path):
    session = start(tmp_path, ["a.jpg"], labels=["cat", "dog", "bird"])

    session.select_label_number(3)
    assert session.label == "bird"

    session.select_label_number(4)  # no such label: ignored
    assert session.label == "bird"


def test_skip_records_nothing_and_image_returns_next_session(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])
    session.add_box(0.1, 0.1, 0.2, 0.2)

    session.skip()

    assert session.image_name == "b.jpg"
    assert Pool.open(tmp_path, labels=["cat", "dog"]).queue() == ["a.jpg", "b.jpg"]


def test_discard_marks_image_discarded_and_moves_on(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])

    session.discard()

    assert session.image_name == "b.jpg"
    assert Pool.open(tmp_path).is_discarded("a.jpg")


def test_summary_counts_what_happened_this_session(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"])
    session.add_box(0.1, 0.1, 0.2, 0.2)
    session.save_next()  # annotated
    session.save_next()  # background image
    session.skip()
    session.discard()
    session.add_box(0.1, 0.1, 0.2, 0.2)
    session.save_next()  # annotated

    summary = session.summary
    assert (summary.annotated, summary.background, summary.skipped, summary.discarded) == (2, 1, 1, 1)


def test_undo_removes_the_most_recent_box(tmp_path):
    session = start(tmp_path, ["a.jpg"])
    session.add_box(0.0, 0.0, 0.2, 0.2)
    session.add_box(0.5, 0.5, 0.7, 0.7)

    session.undo()

    assert session.boxes == [Box("cat", 0.1, 0.1, 0.2, 0.2)]
    session.undo()
    session.undo()  # nothing left: no error
    assert session.boxes == []


def test_delete_at_removes_the_topmost_box_under_the_point(tmp_path):
    session = start(tmp_path, ["a.jpg"])
    session.add_box(0.0, 0.0, 0.6, 0.6)  # big
    session.select_label("dog")
    session.add_box(0.4, 0.4, 0.8, 0.8)  # drawn later, overlaps big one

    assert session.delete_at(0.5, 0.5) is True
    assert [b.label for b in session.boxes] == ["cat"]
    assert session.delete_at(0.9, 0.9) is False
    assert len(session.boxes) == 1


def test_has_unsaved_changes_only_after_editing_boxes(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])
    assert not session.has_unsaved_changes

    session.add_box(0.0, 0.0, 0.2, 0.2)
    assert session.has_unsaved_changes

    session.save_next()
    assert not session.has_unsaved_changes


def test_redo_starts_with_the_existing_boxes(tmp_path):
    make_image(tmp_path, "a.jpg")
    existing = [Box("dog", 0.5, 0.5, 0.2, 0.2)]
    Pool.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", existing)

    session = start(tmp_path, ["a.jpg"], redo=["a.jpg"])

    assert session.boxes == existing
    assert not session.has_unsaved_changes


def make_rotated_jpeg(path):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° clockwise to display
    Image.new("RGB", (40, 20), "white").save(path, "JPEG", exif=exif.tobytes())


@pytest.mark.parametrize("action", ["save_next", "discard"])
def test_saving_or_discarding_makes_a_rotated_image_upright(tmp_path, action):
    make_rotated_jpeg(tmp_path / "a.jpg")
    session = start(tmp_path, ["a.jpg"])

    getattr(session, action)()

    with Image.open(tmp_path / "a.jpg") as image:
        assert image.size == (20, 40)
        assert 0x0112 not in image.getexif()


def test_skip_leaves_a_rotated_image_file_untouched(tmp_path):
    make_rotated_jpeg(tmp_path / "a.jpg")
    before = (tmp_path / "a.jpg").read_bytes()
    session = start(tmp_path, ["a.jpg"])

    session.skip()

    assert (tmp_path / "a.jpg").read_bytes() == before


def test_incomplete_image_shows_its_boxes_and_preselects_the_first_unchecked_label(tmp_path):
    for name in ["a.jpg", "b.jpg"]:
        make_image(tmp_path, name)
    cat = Box("cat", 0.5, 0.5, 0.2, 0.2)
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [cat])
    pool = Pool.open(tmp_path, labels=["cat", "dog", "bird"])

    session = AnnotationSession(pool, pool.queue())

    assert session.image_name == "a.jpg"
    assert session.boxes == [cat]
    assert session.still_to_check == ["dog", "bird"]
    assert session.label == "dog"


def test_unannotated_image_has_nothing_listed_still_to_check(tmp_path):
    session = start(tmp_path, ["a.jpg"])
    assert session.still_to_check == []


def test_save_next_on_an_incomplete_image_completes_it(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    session = AnnotationSession(pool, pool.queue())

    session.add_box(0.1, 0.1, 0.3, 0.3)  # a dog, with "dog" preselected
    session.save_next()

    reopened = Pool.open(tmp_path)
    assert reopened.annotation("a.jpg") == [Box("dog", 0.2, 0.2, 0.2, 0.2)]
    assert reopened.queue() == []


def start_with_broken(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"not a jpeg")
    return start(tmp_path, ["a.jpg", "b.jpg"])


def test_an_unreadable_image_has_no_picture_and_says_why(tmp_path):
    session = start_with_broken(tmp_path)

    assert session.image_name == "a.jpg"
    assert session.image is None
    assert "cannot read this image" in session.error


def test_a_readable_image_is_loaded_upright_with_no_error(tmp_path):
    session = start(tmp_path, ["a.jpg"])

    assert session.image is not None
    assert session.error is None


def test_an_unreadable_image_cannot_be_saved(tmp_path):
    session = start_with_broken(tmp_path)

    with pytest.raises(RuntimeError):
        session.save_next()

    assert session.image_name == "a.jpg"
    assert session.pool.annotation("a.jpg") is None


def test_an_unreadable_image_can_be_discarded_without_touching_the_file(tmp_path):
    session = start_with_broken(tmp_path)

    session.discard()

    assert session.image_name == "b.jpg"
    assert session.error is None
    assert (tmp_path / "a.jpg").read_bytes() == b"not a jpeg"
    assert Pool.open(tmp_path).is_discarded("a.jpg")


def test_an_unreadable_image_can_be_skipped_and_returns_next_session(tmp_path):
    session = start_with_broken(tmp_path)

    session.skip()

    assert session.image_name == "b.jpg"
    assert session.summary.skipped == 1
    assert "a.jpg" in session.pool.queue()


def test_an_image_too_large_to_decode_safely_is_unreadable(tmp_path, monkeypatch):
    make_image(tmp_path, "a.jpg")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)

    session = start(tmp_path, ["a.jpg"])

    assert session.image is None
    assert session.error is not None


def test_previous_shows_the_image_before_with_its_saved_boxes(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])
    session.add_box(0.1, 0.2, 0.5, 0.4)
    session.save_next()

    session.previous()

    assert session.image_name == "a.jpg"
    assert session.position == (1, 2)
    assert session.boxes == [Box("cat", 0.3, 0.3, 0.4, 0.2)]
    assert not session.has_unsaved_changes


def test_previous_on_the_first_image_does_nothing(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])

    assert not session.can_go_back
    session.previous()

    assert session.image_name == "a.jpg"


def test_saving_again_after_previous_replaces_the_annotation_and_counts_again(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])
    session.add_box(0.1, 0.2, 0.5, 0.4)
    session.save_next()

    session.previous()
    session.undo()
    session.save_next()

    assert session.image_name == "b.jpg"
    assert Pool.open(tmp_path).annotation("a.jpg") == []
    assert (session.summary.annotated, session.summary.background) == (1, 1)


def test_previous_reaches_skipped_and_discarded_images(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg", "c.jpg"])
    session.skip()
    session.discard()

    session.previous()
    assert session.image_name == "b.jpg"
    assert session.boxes == []
    session.add_box(0.1, 0.1, 0.3, 0.3)
    session.save_next()  # recovers the Discarded image

    pool = Pool.open(tmp_path)
    assert not pool.is_discarded("b.jpg")
    assert pool.annotation("b.jpg") == [Box("cat", 0.2, 0.2, 0.2, 0.2)]

    session.previous()
    session.previous()
    assert session.image_name == "a.jpg"
    assert pool.annotation("a.jpg") is None


def test_previous_from_the_end_returns_to_the_last_image(tmp_path):
    session = start(tmp_path, ["a.jpg"])
    session.save_next()
    assert session.done

    session.previous()

    assert session.image_name == "a.jpg"


# --- a session for some Labels only (ADR 0034) --------------------------------------------


def some_labels_session(tmp_path, boxes=None, checked=None):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    pool = Pool.open(tmp_path, labels=["cat", "dog", "bird"])
    if boxes is not None:
        pool.save_annotation("a.jpg", boxes, checked=checked)
    return pool, AnnotationSession(pool, pool.queue(only=["dog", "bird"]), only=["bird", "dog"])


CAT = Box("cat", 0.2, 0.2, 0.1, 0.1)


def test_a_session_checks_only_its_labels_in_label_set_order(tmp_path):
    pool, session = some_labels_session(tmp_path)

    assert session.checking == ["dog", "bird"]
    assert session.label == "dog"  # the first Label being checked
    session.save_next()

    assert pool.checked_labels("a.jpg") == ["dog", "bird"]


def test_only_the_labels_being_checked_can_be_selected(tmp_path):
    _, session = some_labels_session(tmp_path)

    session.select_label_number(1)  # cat: not being checked
    assert session.label == "dog"
    session.select_label_number(3)
    assert session.label == "bird"
    with pytest.raises(ValueError):
        session.select_label("cat")


def test_boxes_of_other_labels_are_locked_and_kept_when_saved(tmp_path):
    pool, session = some_labels_session(tmp_path, [CAT], checked=["cat"])

    assert session.locked == [CAT] and session.boxes == []
    assert not session.delete_at(0.2, 0.2)  # a locked Box is never deleted
    session.add_box(0.5, 0.5, 0.7, 0.7)
    session.undo()
    session.undo()  # nothing of its own left to undo: the locked Box stays
    session.add_box(0.5, 0.5, 0.7, 0.7)
    session.save_next()

    saved = pool.annotation("a.jpg")
    assert saved[0] == CAT and [b.label for b in saved] == ["cat", "dog"]
    assert pool.checked_labels("a.jpg") == ["cat", "dog", "bird"]


def test_the_summary_counts_by_the_labels_being_checked(tmp_path):
    _, session = some_labels_session(tmp_path, [CAT], checked=["cat"])

    session.save_next()  # only a cat Box: no dog or bird found

    assert session.summary.background == 1 and session.summary.annotated == 0


def test_an_ordinary_session_checks_every_label_and_locks_nothing(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    pool.save_annotation("a.jpg", [CAT], checked=["dog"])

    session = AnnotationSession(pool, pool.queue())

    assert session.checking == ["cat", "dog"] and session.locked == [] and session.boxes == [CAT]


def test_set_boxes_replaces_the_editable_boxes_and_keeps_them_on_the_image(tmp_path):
    session = start(tmp_path, ["a.jpg"])
    session.add_box(0.1, 0.1, 0.2, 0.2)

    session.set_boxes([Box("dog", 0.5, 0.5, 0.2, 0.4), Box("cat", 0.0500001, 0.5, 0.1000002, 0.2)])
    session.save_next()

    # a Box past the edge by rounding only is pulled back onto the image
    assert Pool.open(tmp_path).annotation("a.jpg") == [Box("dog", 0.5, 0.5, 0.2, 0.4), Box("cat", 0.05, 0.5, 0.1, 0.2)]


@pytest.mark.parametrize("box", [
    Box("bird", 0.5, 0.5, 0.2, 0.2),  # not in the Label set
    Box("cat", 0.5, 0.5, 0.0, 0.2),
    Box("cat", 0.95, 0.5, 0.2, 0.2),  # past the right edge
    Box("cat", 0.5, 0.05, 0.2, 0.2),  # past the top
])
def test_set_boxes_refuses_a_box_and_changes_nothing(tmp_path, box):
    session = start(tmp_path, ["a.jpg"])
    session.add_box(0.1, 0.1, 0.2, 0.2)
    before = list(session.boxes)

    with pytest.raises(ValueError):
        session.set_boxes([Box("dog", 0.5, 0.5, 0.2, 0.2), box])

    assert session.boxes == before


def test_set_boxes_refuses_labels_the_session_does_not_check(tmp_path):
    for name in ["a.jpg"]:
        make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    pool.save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.2, 0.2)])
    session = AnnotationSession(pool, pool.queue(redo=["a.jpg"]), only=["dog"])

    with pytest.raises(ValueError, match="does not check"):
        session.set_boxes([Box("cat", 0.3, 0.3, 0.1, 0.1)])
    session.set_boxes([Box("dog", 0.3, 0.3, 0.1, 0.1)])
    session.save_next()

    assert Pool.open(tmp_path).annotation("a.jpg") == [Box("cat", 0.5, 0.5, 0.2, 0.2), Box("dog", 0.3, 0.3, 0.1, 0.1)]


def test_path_at_names_the_images_of_the_queue(tmp_path):
    session = start(tmp_path, ["a.jpg", "b.jpg"])

    assert session.path_at(1) == tmp_path / "a.jpg"
    assert session.path_at(2) == tmp_path / "b.jpg"
    assert session.path_at(0) is None
    assert session.path_at(3) is None


# --- Suggestions (ADR 0045) -----------------------------------------------------------------------

CAT = Box("cat", 0.3, 0.3, 0.2, 0.2)
DOG = Box("dog", 0.7, 0.7, 0.2, 0.2)


def suggesting(tmp_path, names=("a.jpg", "b.jpg"), suggestions=(CAT, DOG), only=None, redo=None):
    for name in names:
        if not (tmp_path / name).exists():
            make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    return AnnotationSession(pool, pool.queue(redo=redo, only=only), only=only,
                             suggest=lambda image: list(suggestions), suggesting_from="001-yolo26m")


def test_an_image_starts_with_its_suggestions_and_save_next_keeps_them(tmp_path):
    session = suggesting(tmp_path)

    assert session.boxes == [CAT, DOG]
    assert session.is_suggestion(CAT) and session.has_unsaved_changes
    session.save_next()

    assert Pool.open(tmp_path).annotation("a.jpg") == [CAT, DOG]
    assert (session.summary.annotated, session.summary.suggested, session.summary.kept) == (1, 2, 2)


def test_a_deleted_suggestion_is_not_saved_and_a_drawn_box_is_no_suggestion(tmp_path):
    session = suggesting(tmp_path)

    assert session.delete_at(0.7, 0.7)
    session.add_box(0.0, 0.0, 0.1, 0.1)
    assert not session.is_suggestion(session.boxes[-1])
    session.save_next()

    assert Pool.open(tmp_path).annotation("a.jpg") == [CAT, Box("cat", 0.05, 0.05, 0.1, 0.1)]
    assert (session.summary.suggested, session.summary.kept) == (2, 1)


def test_going_back_brings_no_deleted_suggestion_back(tmp_path):
    session = suggesting(tmp_path)
    session.delete_at(0.7, 0.7)
    session.save_next()

    session.previous()

    assert session.boxes == [CAT] and session.suggestions == []  # a.jpg is checked for every Label now


def test_an_incomplete_image_is_suggested_only_the_labels_it_still_needs(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])

    session = suggesting(tmp_path, names=["a.jpg"])

    assert session.image_name == "a.jpg" and session.suggestions == [DOG]


def test_a_session_for_some_labels_is_suggested_only_those(tmp_path):
    session = suggesting(tmp_path, only=["dog"])

    assert session.boxes == [DOG] and session.locked == []


def test_a_suggestion_over_a_box_already_there_is_left_out(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [Box("cat", 0.31, 0.3, 0.2, 0.2)])  # not yet checked for dog
    near_dog = Box("dog", 0.31, 0.3, 0.2, 0.2)  # another Label over it is another object

    session = suggesting(tmp_path, names=["a.jpg"], suggestions=(CAT, near_dog))

    assert session.suggestions == [near_dog]


def test_an_unreadable_image_gets_no_suggestions(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"not an image")

    session = suggesting(tmp_path, names=["a.jpg"])

    assert session.error and session.boxes == []
