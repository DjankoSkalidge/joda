"""add-to-pool end to end, on made-up images and (where ffmpeg exists) videos.

Ported from the dataset-picker tests when the tool moved here.
"""

import itertools
import random
import shutil
import subprocess
import zlib

import numpy as np
import pytest
from PIL import Image

from joda import cli
from joda.add_to_pool import checks
from joda.add_to_pool.shares import ShareType, allocate
from joda.add_to_pool import tool
from joda.errors import JodaError
from joda.manifest import MANIFEST_FILENAME, Pick, earlier_picks
from joda.media import MediaTypes
from joda.pool import METADATA_FILENAME, Pool

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def noise(path, size=(400, 400), seed=0):
    """A detailed image: neither blank nor blurry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)


def images(folder, number, prefix="img"):
    for index in range(number):
        noise(folder / f"{prefix}{index:03d}.png", seed=zlib.crc32(f"{folder}/{index}".encode()))


def video(path, seconds=10, size="400x400"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s={size}:d={seconds}:r=10",
         "-c:v", "mpeg4", "-q:v", "2", str(path)],
        check=True,
    )


def make_pool(folder):
    """What `joda init` leaves: a folder holding a Metadata file."""
    folder.mkdir(parents=True, exist_ok=True)
    Pool.create(folder, ["cat"], {})
    return folder


def add_to_pool(source, pool, **options):
    """add-to-pool into a Pool, made first when the test has not made it already."""
    if not (pool / METADATA_FILENAME).exists():
        make_pool(pool)
    return tool.add_to_pool(source, pool, **options)


def picks(pool):
    return earlier_picks(pool)


def sources(pool):
    return [pick.source for pick in picks(pool)]


# --- dividing picks -----------------------------------------------------------------------


def test_equal_shares_pass_what_a_small_folder_cannot_fill_to_the_others():
    caps = {"alice": 5000, "bob": 200, "carol": 20}
    quotas = allocate(300, {k: 1.0 for k in caps}, caps, random.Random(0))
    assert quotas == {"alice": 140, "bob": 140, "carol": 20}


def test_square_shares_follow_the_square_root_of_size():
    caps = {"big": 1600, "small": 100}
    quotas = allocate(50, {"big": 40.0, "small": 10.0}, caps, random.Random(0))
    assert quotas == {"big": 40, "small": 10}


def test_shares_never_exceed_what_there_is():
    quotas = allocate(100, {"a": 1.0, "b": 1.0}, {"a": 3, "b": 4}, random.Random(0))
    assert quotas == {"a": 3, "b": 4}


def test_rounding_still_hands_out_every_pick():
    quotas = allocate(10, {k: 1.0 for k in "abc"}, {k: 100 for k in "abc"}, random.Random(0))
    assert sum(quotas.values()) == 10
    assert sorted(quotas.values()) == [3, 3, 4]


# --- usefulness checks --------------------------------------------------------------------


@pytest.mark.parametrize("colour, word", [(5, "dark"), (250, "light"), (128, "flat")])
def test_blank_pictures_are_recognised(colour, word):
    assert word in checks.blank_reason(Image.new("RGB", (400, 400), (colour,) * 3))


def test_a_dim_but_detailed_picture_is_not_blank():
    pixels = np.random.default_rng(0).integers(10, 100, (400, 400, 3), dtype=np.uint8)
    assert checks.blank_reason(Image.fromarray(pixels)) is None


def test_a_smooth_gradient_scores_as_blurry_and_noise_as_sharp():
    gradient = Image.fromarray(np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (400, 1)))
    detailed = Image.fromarray(np.random.default_rng(0).integers(0, 256, (400, 400), dtype=np.uint8))
    assert checks.blur_score(gradient) < 20
    assert checks.blur_score(detailed) > 100


def test_a_pick_reads_back_from_its_manifest_text(tmp_path):
    for pick in (Pick(tmp_path / "a@b.jpg"), Pick(tmp_path / "trip.mp4", 83.25)):
        assert Pick.parse(str(pick)) == pick


# --- the tool -----------------------------------------------------------------------------


def test_writes_numbered_jpegs_and_a_manifest(tmp_path):
    images(tmp_path / "src" / "a", 5)
    result = add_to_pool(tmp_path / "src", tmp_path / "out", count=3, seed=7, command="joda x")
    assert result.written == 3
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["0001.jpg", "0002.jpg", "0003.jpg", METADATA_FILENAME, MANIFEST_FILENAME]
    with Image.open(tmp_path / "out" / "0001.jpg") as picture:
        assert picture.format == "JPEG"
        assert picture.size == (400, 400)  # never resized
    text = (tmp_path / "out" / MANIFEST_FILENAME).read_text()
    assert text.startswith("# joda-pool-manifest run ")
    assert "# seed: 7\n" in text and "# command: joda x\n" in text
    assert "--count 3 --types both --share-type equal --min-size 320 --filter-blur off" in text
    assert text.endswith("# written: 3 of 3\n")
    assert all(path.is_absolute() for path in sources(tmp_path / "out"))


def test_the_same_seed_picks_the_same_files(tmp_path):
    images(tmp_path / "src" / "a", 10)
    images(tmp_path / "src" / "b", 10)
    add_to_pool(tmp_path / "src", tmp_path / "one", count=6, seed=42)
    add_to_pool(tmp_path / "src", tmp_path / "two", count=6, seed=42)
    assert sources(tmp_path / "one") == sources(tmp_path / "two")


def test_without_a_seed_one_is_chosen_and_recorded(tmp_path):
    images(tmp_path / "src", 3)
    result = add_to_pool(tmp_path / "src", tmp_path / "out", count=1)
    assert f"# seed: {result.seed}\n" in (tmp_path / "out" / MANIFEST_FILENAME).read_text()


def test_equal_share_gives_a_small_folder_all_it_has(tmp_path):
    images(tmp_path / "src" / "big", 30)
    images(tmp_path / "src" / "small", 3)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=10, seed=1)
    folders = [path.parent.name for path in sources(tmp_path / "out")]
    assert folders.count("small") == 3 and folders.count("big") == 7


def test_square_share_gives_bigger_folders_more(tmp_path):
    images(tmp_path / "src" / "big", 16)
    images(tmp_path / "src" / "small", 4)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=6, seed=1, share_type=ShareType.SQUARE)
    folders = [path.parent.name for path in sources(tmp_path / "out")]
    assert folders.count("big") == 4 and folders.count("small") == 2


def test_every_folder_holding_media_gets_its_own_share(tmp_path):
    images(tmp_path / "src" / "alice" / "2020", 10)
    images(tmp_path / "src" / "alice" / "2021", 10)
    images(tmp_path / "src" / "bob", 10)
    images(tmp_path / "src", 10, prefix="loose")
    add_to_pool(tmp_path / "src", tmp_path / "out", count=8, seed=3)
    folders = [path.parent.name for path in sources(tmp_path / "out")]
    assert {name: folders.count(name) for name in set(folders)} == {
        "2020": 2, "2021": 2, "bob": 2, "src": 2,
    }


def test_random_share_picks_from_one_pool(tmp_path):
    images(tmp_path / "src" / "a", 4)
    images(tmp_path / "src" / "b", 4)
    result = add_to_pool(tmp_path / "src", tmp_path / "out", count=8, share_type=ShareType.RANDOM)
    assert result.written == 8


def test_count_is_an_upper_bound(tmp_path):
    images(tmp_path / "src", 2)
    assert add_to_pool(tmp_path / "src", tmp_path / "out", count=50).written == 2


def test_useless_images_are_skipped(tmp_path):
    noise(tmp_path / "src" / "good.png")
    noise(tmp_path / "src" / "tiny.png", size=(300, 600))
    Image.new("RGB", (400, 400), "black").save(tmp_path / "src" / "black.png")
    (tmp_path / "src" / "broken.jpg").write_bytes(b"not an image")
    add_to_pool(tmp_path / "src", tmp_path / "out", count=10)
    assert [path.name for path in sources(tmp_path / "out")] == ["good.png"]


def test_min_size_can_be_lowered(tmp_path):
    noise(tmp_path / "src" / "small.png", size=(200, 200))
    assert add_to_pool(tmp_path / "src", tmp_path / "out", count=1, min_size=100).written == 1


def test_filter_blur_skips_blurry_images(tmp_path):
    noise(tmp_path / "src" / "sharp.png")
    gradient = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (400, 1))
    Image.fromarray(gradient).convert("RGB").save(tmp_path / "src" / "soft.png")
    add_to_pool(tmp_path / "src", tmp_path / "all", count=5)
    add_to_pool(tmp_path / "src", tmp_path / "sharp", count=5, filter_blur=50)
    assert len(sources(tmp_path / "all")) == 2
    assert [path.name for path in sources(tmp_path / "sharp")] == ["sharp.png"]
    assert "--filter-blur 50" in (tmp_path / "sharp" / MANIFEST_FILENAME).read_text()


def test_transparent_areas_become_white(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 256, (400, 400, 4), dtype=np.uint8)
    pixels[:200, :, 3] = 0  # top half fully transparent
    pixels[200:, :, 3] = 255
    (tmp_path / "src").mkdir()
    Image.fromarray(pixels, "RGBA").save(tmp_path / "src" / "cut-out.png")
    add_to_pool(tmp_path / "src", tmp_path / "out", count=1)
    with Image.open(tmp_path / "out" / "0001.jpg") as picture:
        assert all(value > 245 for value in picture.getpixel((200, 50)))


def test_metadata_is_not_copied(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[0x010F] = "Camera maker"
    (tmp_path / "src").mkdir()
    Image.fromarray(pixels).save(tmp_path / "src" / "photo.jpg", exif=exif)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=1)
    with Image.open(tmp_path / "out" / "0001.jpg") as picture:
        assert not picture.getexif()


def test_ignored_and_reserved_names_are_never_picked(tmp_path):
    noise(tmp_path / "src" / "a" / "profile.png")
    noise(tmp_path / "src" / "a" / "car.png")
    noise(tmp_path / "src" / "a" / "real.png")
    add_to_pool(tmp_path / "src", tmp_path / "out", count=5, ignore=frozenset({"CAR.png"}))
    assert [path.name for path in sources(tmp_path / "out")] == ["real.png"]


def test_earlier_pools_and_the_pool_itself_are_never_picked_from(tmp_path):
    images(tmp_path / "src", 3)
    add_to_pool(tmp_path / "src", tmp_path / "src" / "first", count=3)
    add_to_pool(tmp_path / "src", tmp_path / "src" / "second", count=10)
    second = sources(tmp_path / "src" / "second")
    assert second and all(path.parent == (tmp_path / "src").resolve() for path in second)


def test_an_empty_pool_is_an_error_and_writes_nothing(tmp_path):
    images(tmp_path / "src", 3)
    with pytest.raises(JodaError, match="no videos"):
        add_to_pool(tmp_path / "src", tmp_path / "out", count=1, types=MediaTypes.VIDEOS)
    assert [p.name for p in (tmp_path / "out").iterdir()] == [METADATA_FILENAME]


@needs_ffmpeg
def test_a_video_gives_one_frame_from_its_middle_before_any_second(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=10)
    images(tmp_path / "src", 2)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=3, seed=5)
    moments = [pick.seconds for pick in picks(tmp_path / "out") if pick.seconds is not None]
    assert len(moments) == 1 and 1.0 <= moments[0] <= 9.0


@needs_ffmpeg
def test_videos_give_spread_out_frames_once_the_pool_runs_dry(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=10)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=4, seed=5, frame_gap=1.0)
    moments = sorted(pick.seconds for pick in picks(tmp_path / "out"))
    assert len(moments) == 4
    assert all(1.0 <= m <= 9.0 for m in moments)
    assert all(b - a >= 1.0 for a, b in itertools.pairwise(moments))
    with Image.open(tmp_path / "out" / "0001.jpg") as picture:
        assert picture.size == (400, 400)


@needs_ffmpeg
def test_a_video_shorter_than_the_frame_gap_allows_gives_one_frame(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=10)  # its window, 1 s to 9 s, is shorter than 60 s
    assert add_to_pool(tmp_path / "src", tmp_path / "out", count=4, seed=5).written == 1


@needs_ffmpeg
def test_a_longer_video_gives_frames_the_gap_apart_up_to_what_fits(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=10)  # window 1 s to 9 s: at most 5 frames 2 s apart
    add_to_pool(tmp_path / "src", tmp_path / "out", count=10, seed=3, frame_gap=2.0)
    moments = sorted(pick.seconds for pick in picks(tmp_path / "out"))
    assert 3 <= len(moments) <= 5
    assert all(b - a >= 2.0 for a, b in itertools.pairwise(moments))


@needs_ffmpeg
def test_the_cap_and_the_gap_count_frames_of_earlier_runs(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=10)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=2, seed=1, frame_gap=1.0, max_frames_per_video=3)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=5, seed=2, frame_gap=1.0, max_frames_per_video=3)
    moments = sorted(pick.seconds for pick in picks(tmp_path / "out"))
    assert len(moments) == 3
    assert all(b - a >= 1.0 for a, b in itertools.pairwise(moments))


@pytest.mark.parametrize(("taken", "gap", "expected"), [
    ([], 60, [(10.0, 90.0)]),
    ([50.0], 60, []),  # one frame fills a window shorter than twice the gap
    ([30.0], 10, [(10.0, 20.0), (40.0, 90.0)]),
    ([30.0, 50.0], 10, [(10.0, 20.0), (40.0, 40.0), (60.0, 90.0)]),  # 40 is exactly 10 from both
    ([5.0, 95.0], 10, [(15.0, 85.0)]),  # moments outside the window still keep frames away
])
def test_free_stretches_are_the_window_less_the_gap_around_each_frame(taken, gap, expected):
    assert tool.free_stretches(10.0, 90.0, taken, gap) == expected


def test_a_free_moment_is_drawn_from_what_is_left_and_none_when_full_or_capped(tmp_path):
    picker = tool._Picker(rng=random.Random(0), pool=tmp_path, min_size=1, filter_blur=None, earlier=[],
                          frame_gap=10.0, max_frames=3)
    info = tool.VideoInfo(duration=100.0, width=400, height=400, frames=1000)
    clip = tool.Path("clip.mp4")
    picker._moments[clip] = [30.0, 50.0]
    for _ in range(50):
        moment = picker._free_moment(clip, info)
        assert moment == 40.0 or 10.0 <= moment <= 20.0 or 60.0 <= moment <= 90.0
    picker._moments[clip].append(70.0)
    assert picker._free_moment(clip, info) is None  # capped at 3


@needs_ffmpeg
def test_short_and_small_videos_are_skipped(tmp_path):
    video(tmp_path / "src" / "short.mp4", seconds=0.4)  # 4 frames
    video(tmp_path / "src" / "small.mp4", seconds=5, size="160x120")
    assert add_to_pool(tmp_path / "src", tmp_path / "out", count=3).written == 0


@needs_ffmpeg
def test_a_video_of_five_frames_is_long_enough(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=0.5)  # 5 frames
    assert add_to_pool(tmp_path / "src", tmp_path / "out", count=1).written == 1


@needs_ffmpeg
def test_types_images_leaves_videos_out(tmp_path):
    video(tmp_path / "src" / "clip.mp4")
    images(tmp_path / "src", 1)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=5, types=MediaTypes.IMAGES)
    assert [pick.seconds for pick in picks(tmp_path / "out")] == [None]


def test_ignored_folders_are_skipped_at_any_depth_with_everything_inside(tmp_path):
    noise(tmp_path / "src" / "screens" / "a.png", seed=1)
    noise(tmp_path / "src" / "alice" / "screens_2021" / "b.png", seed=2)
    noise(tmp_path / "src" / "alice" / "screens_2021" / "deep" / "c.png", seed=3)
    noise(tmp_path / "src" / "Screens-old" / "d.png", seed=4)  # matched without case
    noise(tmp_path / "src" / "alice" / "real.png", seed=5)
    noise(tmp_path / "src" / "myscreens" / "e.png", seed=6)  # does not start with "screens"

    add_to_pool(tmp_path / "src", tmp_path / "pool", count=10, ignore_folders=frozenset({"screens*"}))

    assert sorted(path.name for path in sources(tmp_path / "pool")) == ["e.png", "real.png"]
    assert "--ignore-folder screens*" in (tmp_path / "pool" / MANIFEST_FILENAME).read_text()


def test_ignore_accepts_glob_patterns_for_filenames(tmp_path):
    noise(tmp_path / "src" / "IMG_0001.png", seed=1)
    noise(tmp_path / "src" / "sub" / "img_0002.png", seed=2)
    noise(tmp_path / "src" / "keep.png", seed=3)

    add_to_pool(tmp_path / "src", tmp_path / "pool", count=10, ignore=frozenset({"img_*"}))

    assert [path.name for path in sources(tmp_path / "pool")] == ["keep.png"]


def test_adding_again_continues_the_numbering_and_never_repeats_a_source(tmp_path):
    images(tmp_path / "src", 5)
    add_to_pool(tmp_path / "src", tmp_path / "pool", count=3, seed=1)
    first = sources(tmp_path / "pool")
    add_to_pool(tmp_path / "src", tmp_path / "pool", count=3, seed=1)
    every = sources(tmp_path / "pool")
    assert every[:3] == first
    assert len(every) == 5 and len(set(every)) == 5  # nothing picked twice
    names = sorted(p.name for p in (tmp_path / "pool").glob("*.jpg"))
    assert names == [f"{n:04d}.jpg" for n in range(1, 6)]
    text = (tmp_path / "pool" / MANIFEST_FILENAME).read_text()
    assert text.count("# joda-pool-manifest run ") == 2
    assert "# written: 2 of 3\n" in text


def test_pool_without_a_manifest_gets_one_with_a_warning_and_numbering_continues(tmp_path, caplog):
    images(tmp_path / "src", 3)
    pool = tmp_path / "pool"
    pool.mkdir()
    noise(pool / "0007.png", seed=99)  # e.g. added by hand
    Pool.create(pool, ["cat"], {"0007.png": []})

    add_to_pool(tmp_path / "src", pool, count=2, seed=1)

    assert "no manifest.txt" in caplog.text
    assert sorted(p.name for p in pool.glob("*.jpg")) == ["0008.jpg", "0009.jpg"]
    assert len(sources(pool)) == 2
    assert Pool.open(pool).queue() == ["0008.jpg", "0009.jpg"]  # picked images await annotation


def test_a_folder_that_is_not_a_pool_is_refused_and_left_alone(tmp_path):
    images(tmp_path / "src", 2)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("mine")
    with pytest.raises(JodaError, match="not a Pool.*joda init"):
        tool.add_to_pool(tmp_path / "src", tmp_path / "out", count=1)
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("made", ["missing", "empty", "manifest only"])
def test_add_to_pool_never_starts_a_pool_and_points_to_init(tmp_path, made):
    images(tmp_path / "src", 2)
    if made != "missing":
        (tmp_path / "pool").mkdir()
    if made == "manifest only":  # a Pool from before init that was never annotated
        (tmp_path / "pool" / MANIFEST_FILENAME).write_text("# joda-pool-manifest run 2026-01-01\n")

    with pytest.raises(JodaError, match="joda init"):
        tool.add_to_pool(tmp_path / "src", tmp_path / "pool", count=1)
    assert not list(tmp_path.glob("pool/*.jpg"))


def test_a_foreign_manifest_txt_is_refused(tmp_path):
    images(tmp_path / "src", 2)
    make_pool(tmp_path / "pool")
    (tmp_path / "pool" / MANIFEST_FILENAME).write_text("shopping list\n")
    with pytest.raises(JodaError, match="not a Manifest"):
        tool.add_to_pool(tmp_path / "src", tmp_path / "pool", count=1)


# --- the command line ---------------------------------------------------------------------


def test_cli_filter_blur_alone_means_50_and_the_command_is_recorded(tmp_path):
    images(tmp_path / "src", 2)
    make_pool(tmp_path / "pool")
    code = cli.main(["add-to-pool", str(tmp_path / "src"), str(tmp_path / "pool"),
                     "--count", "1", "--share-type", "square", "--filter-blur"])
    assert code == 0
    text = (tmp_path / "pool" / MANIFEST_FILENAME).read_text()
    assert "--share-type square" in text and "--filter-blur 50" in text
    assert "--frame-gap 60 --max-frames-per-video 10" in text
    assert "# command: joda add-to-pool " in text


@pytest.mark.parametrize("option", [["--frame-gap", "0"], ["--frame-gap", "-5"], ["--max-frames-per-video", "0"]])
def test_cli_refuses_a_frame_gap_or_cap_it_cannot_pick_with(tmp_path, capsys, option):
    images(tmp_path / "src", 2)
    make_pool(tmp_path / "pool")
    with pytest.raises(SystemExit):
        cli.main(["add-to-pool", str(tmp_path / "src"), str(tmp_path / "pool"), "--count", "1", *option])
    assert option[0] in capsys.readouterr().err


def test_cli_reports_source_without_media(tmp_path, capsys):
    (tmp_path / "src").mkdir()
    make_pool(tmp_path / "pool")
    assert cli.main(["add-to-pool", str(tmp_path / "src"), str(tmp_path / "pool"), "--count", "1"]) == 1
    assert "no images or videos" in capsys.readouterr().err


def test_cli_ignore_folder_can_be_repeated(tmp_path):
    noise(tmp_path / "src" / "screens" / "a.png", seed=1)
    noise(tmp_path / "src" / "Screenshots" / "b.png", seed=2)
    noise(tmp_path / "src" / "photos" / "c.png", seed=3)
    make_pool(tmp_path / "pool")

    code = cli.main(["add-to-pool", str(tmp_path / "src"), str(tmp_path / "pool"), "--count", "5",
                     "--ignore-folder", "screens", "--ignore-folder", "screenshot*"])

    assert code == 0
    assert [path.name for path in sources(tmp_path / "pool")] == ["c.png"]


def test_cli_adds_to_the_pool_of_a_project(tmp_path):
    images(tmp_path / "src", 2)
    cli.main(["init", str(tmp_path / "cats"), "--labels", "cat"])

    code = cli.main(["add-to-pool", str(tmp_path / "src"), str(tmp_path / "cats"), "--count", "2"])

    assert code == 0
    assert sorted(p.name for p in (tmp_path / "cats" / "pool").glob("*.jpg")) == ["0001.jpg", "0002.jpg"]
    assert not list((tmp_path / "cats").glob("*.jpg"))


def test_refuses_a_pool_another_command_has_open_and_writes_nothing(tmp_path):
    from joda.lock import hold_pool

    images(tmp_path / "src" / "a", 5)
    pool = make_pool(tmp_path / "out")

    with hold_pool(pool, "joda annotate out"):
        with pytest.raises(JodaError, match="is open in joda annotate out"):
            tool.add_to_pool(tmp_path / "src", pool, count=3)

    assert sorted(p.name for p in pool.iterdir()) == [METADATA_FILENAME]


# --- a single file (ADR 0019) ----------------------------------------------------------------


def test_a_single_image_is_added_as_it_is(tmp_path):
    noise(tmp_path / "src" / "one.png", seed=1)
    images(tmp_path / "src", 3)  # its neighbours are never picked

    result = add_to_pool(tmp_path / "src" / "one.png", tmp_path / "out", count=1)

    assert result.written == 1
    assert sources(tmp_path / "out") == [(tmp_path / "src" / "one.png").resolve()]


def test_a_single_file_is_added_even_if_an_ignore_pattern_matches_it(tmp_path):
    noise(tmp_path / "src" / "IMG_1.png", seed=1)
    result = add_to_pool(tmp_path / "src" / "IMG_1.png", tmp_path / "out", count=1, ignore=frozenset({"img_*"}))
    assert result.written == 1


@needs_ffmpeg
def test_a_single_video_gives_one_frame(tmp_path):
    video(tmp_path / "src" / "clip.mp4", seconds=10)
    add_to_pool(tmp_path / "src" / "clip.mp4", tmp_path / "out", count=1, seed=3)
    [pick] = picks(tmp_path / "out")
    assert pick.source == (tmp_path / "src" / "clip.mp4").resolve() and 1.0 <= pick.seconds <= 9.0


def test_a_single_file_of_another_kind_is_refused_and_writes_nothing(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")
    with pytest.raises(JodaError, match="not a photo or video"):
        add_to_pool(tmp_path / "notes.txt", tmp_path / "out", count=1)
    assert [p.name for p in (tmp_path / "out").iterdir()] == [METADATA_FILENAME]


def test_a_single_file_in_a_pool_is_refused(tmp_path):
    images(tmp_path / "src", 1)
    add_to_pool(tmp_path / "src", tmp_path / "out", count=1)
    with pytest.raises(JodaError, match="in a Pool already"):
        add_to_pool(tmp_path / "out" / "0001.jpg", tmp_path / "out", count=1)


def test_a_single_image_with_types_videos_finds_nothing(tmp_path):
    noise(tmp_path / "one.png", seed=1)
    with pytest.raises(JodaError, match="no videos"):
        add_to_pool(tmp_path / "one.png", tmp_path / "out", count=1, types=MediaTypes.VIDEOS)


def test_a_recorded_source_takes_the_place_of_the_path_in_the_manifest(tmp_path):
    noise(tmp_path / "upload" / "IMG_2041.png", seed=1)

    add_to_pool(tmp_path / "upload" / "IMG_2041.png", tmp_path / "out", count=1,
                recorded_source="upload:IMG_2041.png")

    text = (tmp_path / "out" / MANIFEST_FILENAME).read_text()
    assert "0001.jpg\tupload:IMG_2041.png\n" in text
    assert "# source: upload:IMG_2041.png\n" in text
    assert str(tmp_path) not in text


@needs_ffmpeg
def test_a_recorded_video_source_keeps_the_frames_moment(tmp_path):
    video(tmp_path / "upload" / "clip.mp4")
    add_to_pool(tmp_path / "upload" / "clip.mp4", tmp_path / "out", count=1, recorded_source="upload:clip.mp4")
    [pick] = picks(tmp_path / "out")
    assert str(pick.source) == "upload:clip.mp4" and pick.seconds is not None


@pytest.mark.parametrize("recorded", ["", "  ", "upload:a\tb.jpg", "upload:a\nb.jpg"])
def test_a_recorded_source_must_fit_on_one_manifest_line(tmp_path, recorded):
    noise(tmp_path / "one.png", seed=1)
    with pytest.raises(JodaError, match="not a recorded source"):
        add_to_pool(tmp_path / "one.png", tmp_path / "out", count=1, recorded_source=recorded)


def test_a_recorded_source_is_refused_for_a_folder(tmp_path):
    images(tmp_path / "src", 1)
    with pytest.raises(JodaError, match="only for a single file"):
        add_to_pool(tmp_path / "src", tmp_path / "out", count=1, recorded_source="upload:x")


def test_cli_adds_a_single_file_with_a_recorded_source(tmp_path):
    noise(tmp_path / "one.png", seed=1)
    make_pool(tmp_path / "pool")

    code = cli.main(["add-to-pool", str(tmp_path / "one.png"), str(tmp_path / "pool"), "--count", "1",
                     "--recorded-source", "upload:one.png"])

    assert code == 0
    assert [str(s) for s in sources(tmp_path / "pool")] == ["upload:one.png"]


def test_cli_refuses_a_recorded_source_for_a_folder(tmp_path, capsys):
    images(tmp_path / "src", 1)
    make_pool(tmp_path / "pool")
    with pytest.raises(SystemExit):
        cli.main(["add-to-pool", str(tmp_path / "src"), str(tmp_path / "pool"), "--count", "1",
                  "--recorded-source", "upload:x"])
    assert "only for a single-file SOURCE" in capsys.readouterr().err
