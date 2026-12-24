import sys, types
import pytest
import gradio as gr
import app

def test_consent_gate():
    with pytest.raises(gr.Error): app.run_scan('unused.nii',False)

def test_gpu_failure_never_returns_predictions(monkeypatch):
    monkeypatch.setattr(app,'load_upload',lambda _: (None,None))
    def fail(_): raise RuntimeError('simulated unavailable GPU')
    monkeypatch.setattr(app,'infer',fail)
    app.RATE.clear()
    with pytest.raises(gr.Error,match='did not complete'):
        app.run_scan('fixture.nii',True)

def test_rate_limit():
    app.RATE.clear()
    for _ in range(3): app.rate_limit(None)
    with pytest.raises(gr.Error,match='wait'): app.rate_limit(None)
    app.RATE.clear()

def test_no_cache_is_not_faked(monkeypatch,tmp_path):
    monkeypatch.setattr(app,'CACHE',tmp_path)
    with pytest.raises(gr.Error,match='No real cached masks'):
        app.sample('missing',True,True)


def test_export_preserves_the_displayed_views(monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image
    from test_webcore import dataset
    monkeypatch.setattr(app, 'RUNTIME', tmp_path)
    data = dataset()
    frames = [np.asarray(image) for image in app.slices(data, 5, 7, 6, 700, -50, 0, False, False)]
    pdf, paths = app.export_current_views(data, *frames)
    assert open(pdf, 'rb').read(4) == b'%PDF'
    assert len(paths) == 3
    for path, expected in zip(paths, frames):
        with Image.open(path) as actual:
            assert np.array_equal(np.asarray(actual), expected)


@pytest.mark.parametrize('data,frames', [
    (None, (None, None, None)),
    ({'inferred': False}, (None, None, None)),
    ({'inferred': True}, (None, None, None)),
])
def test_export_requires_results_and_three_views(data, frames):
    with pytest.raises(gr.Error):
        app.export_current_views(data, *frames)


def test_failed_export_cleans_up_without_discarding_results(monkeypatch, tmp_path):
    import numpy as np
    from test_webcore import dataset
    monkeypatch.setattr(app, 'RUNTIME', tmp_path)
    def fail(*args):
        raise OSError('simulated PDF failure')
    monkeypatch.setattr(app, 'export_pdf', fail)
    data = dataset()
    tumor = data['tumor'].copy()
    frames = [np.asarray(image) for image in app.slices(data, 5, 7, 6, 400, 50, .45, True, True)]
    with pytest.raises(gr.Error, match='results are still available'):
        app.export_current_views(data, *frames)
    assert list(tmp_path.iterdir()) == []
    assert np.array_equal(data['tumor'], tumor)


def test_new_results_reset_controls_and_mesh_cache():
    import numpy as np
    from test_webcore import dataset
    first = dict(zip(app.outputs, app.present(dataset())))
    second = dict(zip(app.outputs, app.present(dataset())))
    values = [first[control]['value'] for control in app.view_controls]
    assert values == list(app.VIEW_DEFAULTS.values())
    data = first[app.state]
    positions = [first[control]['value'] for control in (app.z, app.y, app.x)]
    expected = app.slices(data, *positions, *values[:5])
    for control, image in zip((app.axial, app.coronal, app.sagittal), expected):
        assert np.array_equal(np.asarray(first[control]), np.asarray(image))
    assert first[app.pdf] is None and first[app.screenshots] is None
    assert first[app.geometry_state] is not second[app.geometry_state]
    assert first[app.camera_state] != second[app.camera_state]


def test_camera_reset_reuses_surfaces():
    from test_webcore import dataset
    data = dataset()
    figure, geometry = app.update_mesh(data, None, .55, True, True, 'original-camera')
    reset_figure, reset_geometry, revision = app.reset_mesh(data, geometry, .55, True, True, 'original-camera')
    assert reset_geometry is geometry
    assert revision != 'original-camera'
    assert reset_figure.layout.uirevision == revision
    assert [trace.to_plotly_json() for trace in figure.data] == [trace.to_plotly_json() for trace in reset_figure.data]


def test_invalid_upload_does_not_consume_inference_allowance(monkeypatch):
    monkeypatch.setattr(app, 'RATE', {})
    def fail(path):
        raise ValueError('Unsupported CT fixture')
    monkeypatch.setattr(app, 'load_upload', fail)
    with pytest.raises(gr.Error, match='Unsupported CT'):
        app.run_scan('invalid.nii', True)
    assert app.RATE == {}


@pytest.mark.parametrize('stage,expected', [
    ('upload', 'could not be read or preprocessed'),
    ('inference', 'Live inference did not complete'),
    ('model setup', 'checkpoint could not be loaded'),
    ('restoration', 'results could not be restored or displayed'),
    ('display', 'results could not be restored or displayed'),
])
def test_failures_identify_the_stage_without_logging_scan_details(monkeypatch, caplog, stage, expected):
    from test_webcore import dataset
    monkeypatch.setattr(app, 'RATE', {})
    monkeypatch.setattr(app, 'load_upload', lambda path: (None, None))
    monkeypatch.setattr(app, 'infer', lambda volume: (None, 0, None))
    monkeypatch.setattr(app, 'data_from', lambda *args: dataset())
    def fail(*args):
        error = app.ModelUnavailableError if stage == 'model setup' else RuntimeError
        raise error('private-scan-identifier')
    target = {'upload': 'load_upload', 'inference': 'infer', 'model setup': 'infer',
              'restoration': 'data_from', 'display': 'present'}[stage]
    monkeypatch.setattr(app, target, fail)
    with pytest.raises(gr.Error, match=expected) as failure:
        app.run_scan('fixture.nii', True)
    assert 'private-scan-identifier' not in str(failure.value)
    assert 'private-scan-identifier' not in caplog.text
    assert 'exception_type=' in caplog.text


def test_failed_validated_inference_attempts_count_toward_ip_limit(monkeypatch):
    monkeypatch.setattr(app, 'RATE', {})
    monkeypatch.setattr(app, 'load_upload', lambda path: (None, None))
    def fail(volume):
        raise RuntimeError('simulated unavailable GPU')
    monkeypatch.setattr(app, 'infer', fail)
    for _ in range(3):
        with pytest.raises(gr.Error, match='Live inference did not complete'):
            app.run_scan('valid-fixture.nii', True)
    with pytest.raises(gr.Error, match='per IP address'):
        app.run_scan('valid-fixture.nii', True)


def test_separate_ip_addresses_have_separate_allowances(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(app, 'RATE', {})
    first = SimpleNamespace(client=SimpleNamespace(host='192.0.2.1'))
    second = SimpleNamespace(client=SimpleNamespace(host='192.0.2.2'))
    for _ in range(3):
        app.rate_limit(first)
    with pytest.raises(gr.Error, match='per IP address'):
        app.rate_limit(first)
    app.rate_limit(second)


def test_preview_skips_model_preprocessing_and_inference(monkeypatch, tmp_path):
    import SimpleITK as sitk
    import webcore
    from test_webcore import scan
    path = tmp_path / 'ct.nii.gz'
    original = scan()
    sitk.WriteImage(original, str(path))
    def unexpected(*args, **kwargs):
        pytest.fail('Preview must not preprocess or run the model')
    monkeypatch.setattr(webcore, 'preprocess', unexpected)
    monkeypatch.setattr(app, 'infer', unexpected)
    monkeypatch.setattr(app, 'RATE', {})
    result = dict(zip(app.outputs, app.preview(str(path), True)))
    assert result[app.state]['inferred'] is False
    assert result[app.state]['original_spacing'] == original.GetSpacing()
    assert result[app.regions_state] == []
    assert app.RATE == {}


def test_recorded_demo_does_not_load_the_model(monkeypatch):
    import runtime
    monkeypatch.setattr(runtime, 'MODEL', None)
    def unexpected():
        pytest.fail('Recorded results must not initialize weights')
    monkeypatch.setattr(runtime, 'get_model', unexpected)
    result = dict(zip(app.outputs, app.sample('MSD_pancreas_045', True, True)))
    assert result[app.regions_state]
    assert runtime.MODEL is None


def test_region_jump_centers_all_views_and_keeps_viewer_settings():
    import numpy as np
    from test_webcore import dataset
    data = dataset()
    data['tumor'][9:11, 13:15, 16:18] = 1
    regions = app.tumor_regions(data)
    result = app.jump_to_region(data, regions, '2', 700, -30, .2, False, True)
    positions = [update['value'] for update in result[:3]]
    assert tuple(positions) == regions[1]['center']
    assert data['tumor'][tuple(positions)] == 1
    expected = app.slices(data, *positions, 700, -30, .2, False, True)
    for actual, image in zip(result[3:], expected):
        assert np.array_equal(np.asarray(actual), np.asarray(image))


def test_region_navigation_is_disabled_after_clear_or_empty_result():
    from test_webcore import dataset
    cleared = app.clear_results()
    assert cleared[app.regions_state] == []
    assert cleared[app.region_choice]['value'] is None
    assert cleared[app.jump]['interactive'] is False
    data = dataset()
    data['tumor'][:] = 0
    finished = app.finish_scan(data, 'Ready', [])
    assert finished[app.region_choice]['interactive'] is False
    assert finished[app.jump]['interactive'] is False
    with pytest.raises(gr.Error, match='Select a predicted tumor region'):
        app.jump_to_region(None, [], None, 400, 50, .45, True, True)
