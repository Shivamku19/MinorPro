from types import SimpleNamespace as NS

from core.photo_check import check_photo, person_fraction


def _seg(*dets, w=1000, h=1000):
    return NS(image_width=w, image_height=h,
              detections=[NS(class_name=c, confidence=f) for c, f in dets])


def _person(x1, y1, x2, y2):
    return NS(class_name="person", bbox=(x1, y1, x2, y2))


def test_no_detections_rejected():
    assert not check_photo(_seg(), []).ok


def test_portrait_rejected():
    v = check_photo(_seg(("landslide debris", 0.4)), [_person(100, 100, 900, 900)])
    assert not v.ok and "people" in v.title


def test_landslide_accepted():
    assert check_photo(_seg(("landslide scar", 0.8), ("landslide debris", 0.6)), []).ok


def test_scar_overrides_people():
    assert check_photo(_seg(("landslide scar", 0.7)), [_person(0, 0, 500, 500)]).ok


def test_small_person_ignored():
    assert check_photo(_seg(("landslide debris", 0.5)), [_person(0, 0, 100, 100)]).ok


def test_person_fraction_sums():
    assert abs(person_fraction([_person(0, 0, 100, 100)] * 3, 100, 100) - 1.0) < 1e-9


def test_person_fraction_handles_invalid_dimensions_and_clips_boxes():
    assert person_fraction([_person(0, 0, 100, 100)], 0, 100) == 0.0
    assert person_fraction([_person(0, 0, 100, 100)], -50, 100) == 0.0
    assert abs(person_fraction([_person(-50, -50, 50, 50)], 100, 100) - 0.25) < 1e-9


def test_scar_check_is_case_insensitive():
    assert check_photo(_seg(("Landslide Scar", 0.7)), [_person(0, 0, 500, 500)]).ok


def test_image_resolution_warning():
    from core.photo_check import image_resolution_warning

    assert image_resolution_warning(1200, 800) is None
    assert "small" in (image_resolution_warning(320, 240) or "").lower()
    assert image_resolution_warning(0, 100) is not None


def test_image_aspect_label_and_file_size_warning():
    from core.photo_check import image_aspect_label, photo_file_size_warning

    assert image_aspect_label(1200, 800) == "Landscape"
    assert image_aspect_label(600, 900) == "Portrait"
    assert image_aspect_label(800, 800) == "Square"
    assert image_aspect_label(0, 800) == "Unknown"

    assert photo_file_size_warning(500 * 1024) is None
    assert "small" in (photo_file_size_warning(5 * 1024) or "").lower()
    assert "large" in (photo_file_size_warning(25 * 1024 * 1024) or "").lower()
