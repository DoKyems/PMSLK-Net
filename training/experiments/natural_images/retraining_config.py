import config as main_config


learning_rate = 1e-4


def configure_dataset(dataset_key):
    main_config.configure_dataset(dataset_key)
    sync_from_main_config()


def sync_from_main_config():
    global REPOSITORY_ROOT, train_dir, val_dir, test_dir, dataset_name
    global num_classes, image_size, batch_size, epochs, weight_decay
    global use_amp, amp_init_scale, dataset_fingerprint
    REPOSITORY_ROOT = main_config.REPOSITORY_ROOT
    train_dir = main_config.train_dir
    val_dir = main_config.val_dir
    test_dir = main_config.test_dir
    dataset_name = main_config.dataset_name
    num_classes = main_config.num_classes
    image_size = main_config.image_size
    batch_size = main_config.batch_size
    epochs = main_config.epochs
    weight_decay = main_config.weight_decay
    use_amp = main_config.use_amp
    amp_init_scale = main_config.amp_init_scale
    dataset_fingerprint = main_config.dataset_fingerprint


sync_from_main_config()
