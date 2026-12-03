#%% modules setup

# Managing logging
import logging
import modules.logging_config  # noqa: F401 (registers the TRACE level as a side effect)

# Managing data
import h5py
import os

logger_functions = logging.getLogger(__name__)

#%% Managing data (same helpers as in local-HOTIs and local-markers-2d-Z2)

def get_fileID(file_list, common_name='datafile'):
    expID = 0
    for file in file_list:
        if file.startswith(common_name) and file.endswith('.h5'):
            stringID = file.split(common_name)[1].split('.h5')[0]
            ID = int(stringID)
            expID = max(ID, expID)
    return expID + 1

def store_my_data(file, name, data):
    try:
        file.create_dataset(name=name, data=data)
    except Exception as ex:
        logger_functions.warning(f'Failed to write {name} in {file} because of exception: {ex}')

def attr_my_data(dataset, attr_name, attr):
    try:
        dataset.attrs.create(name=attr_name, data=attr)
    except Exception as ex:
        logger_functions.warning(f'Failed to write {attr_name} in {dataset} because of exception: {ex}')

def store_my_dict(file, dict):
    for key in dict.keys():
        try:
            file.create_dataset(name=f'{key}', data=dict[key])
        except Exception as ex:
            logger_functions.warning(f'Failed to write key {key} in {file} because of exception: {ex}')

def load_my_data(file_list, directory):
    """
    Loads a list of .h5 files into a nested dictionary data_dict[file][group][subgroup]...[dataset].
    Groups can be nested to any depth (the original helper only went two levels down).
    """
    def read_group(group):
        out = {}
        for key, item in group.items():
            if isinstance(item, h5py.Group):
                out[key] = read_group(item)
            else:
                value = item[()]
                out[key] = value.decode() if isinstance(value, bytes) else value
        return out

    data_dict = {}
    for file in file_list:
        with h5py.File(os.path.join(directory, file), 'r') as f:
            data_dict[file] = read_group(f)
    return data_dict

def load_my_attr(file_list, directory, dataset):
    attr_dict = {}
    for file in file_list:
        file_path = os.path.join(directory, file)
        attr_dict[file] = {}
        with h5py.File(file_path, 'r') as f:
            for att in f[dataset].attrs.keys():
                attr_dict[file][att] = f[dataset].attrs[att]
    return attr_dict
