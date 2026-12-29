"""Test output to and import from hdf5."""

import os
import warnings

import io_test
import numpy as np
import pytest

from tenpy.tools import hdf5_io

h5py = pytest.importorskip('h5py')

datadir_hdf5 = [f for f in io_test.datadir_files if f.endswith('.hdf5')]


def export_to_datadir():
    filename = io_test.get_datadir_filename('exported_from_tenpy_{0}.hdf5')
    data = io_test.gen_example_data()
    with warnings.catch_warnings(record=True) as caught:
        # warnings.filterwarnings("ignore", category=UserWarning)
        with h5py.File(filename, 'w') as f:
            hdf5_io.save_to_hdf5(f, data)
    for w in caught:
        msg = str(w.message)
        expected = 'without explicit HDF5 format' in msg
        if expected:
            expected = any(
                t in msg
                for t in [
                    'io_test.DummyClass',
                    'tenpy.tools.events.EventHandler',
                    'tenpy.tools.events.Listener',
                    'method',
                ]
            )
        if not expected:
            warnings.showwarning(w.message, w.category, w.filename, w.lineno, w.file, w.line)


@pytest.mark.filterwarnings(r'ignore:Hdf5Saver.* object of type.*:UserWarning')
def test_hdf5_export_import(tmp_path):
    """Try subsequent export and import to pickle."""
    data = io_test.gen_example_data()
    io_test.assert_event_handler_example_works(data)  # if this fails, it's not import/export
    filename = tmp_path / 'test.hdf5'
    with h5py.File(str(filename), 'w') as f:
        hdf5_io.save_to_hdf5(f, data)
    with h5py.File(str(filename), 'r') as f:
        data_imported = hdf5_io.load_from_hdf5(f)
    io_test.assert_equal_data(data_imported, data)
    io_test.assert_event_handler_example_works(data_imported)


@pytest.mark.parametrize(
    'dtype',
    [
        np.dtype('float64'),
        np.dtype('int32'),
        np.dtype('complex128'),
        np.dtype('bool'),
        np.dtype([('a', np.int32), ('b', np.float64, (2,))]),
    ],
)
def test_dtype_roundtrip(tmp_path, dtype):
    filename = tmp_path / 'dtype.hdf5'
    with h5py.File(filename, 'w') as f:
        hdf5_io.save_to_hdf5(f, [dtype, dtype])
        assert f['0'].attrs[hdf5_io.ATTR_TYPE] == hdf5_io.REPR_DTYPE
    with h5py.File(filename, 'r') as f:
        loaded = hdf5_io.load_from_hdf5(f)
    assert loaded[0] == dtype
    assert loaded[1] is loaded[0]


@pytest.mark.parametrize('fn', datadir_hdf5)
@pytest.mark.filterwarnings('ignore::FutureWarning')
@pytest.mark.filterwarnings('ignore:unit_cell_width is a new argument:UserWarning')
def test_import_from_datadir(fn):
    version = io_test.parse_version(str(fn).removeprefix('exported_from_tenpy_').removesuffix('.hdf5'))
    print('import ', fn)
    filename = os.path.join(io_test.datadir, fn)
    with h5py.File(filename, 'r') as f:
        data = hdf5_io.load_from_hdf5(f)
    if 'version' in data:
        data_expected = io_test.gen_example_data(data['version'])
        assert io_test.parse_version(data['version']) == version
    else:
        data_expected = io_test.gen_example_data('0.4.0')

    io_test.assert_equal_data(data, data_expected)

    if io_test.parse_version('0.8.0') <= version <= io_test.parse_version('0.9.0'):
        with pytest.raises(ValueError, match='not enough values to unpack'):
            io_test.assert_event_handler_example_works(data)
        pytest.xfail()
    io_test.assert_event_handler_example_works(data)


if __name__ == '__main__':
    export_to_datadir()
