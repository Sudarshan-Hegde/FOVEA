#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

pub fn split_name(split: &Split) -> &'static str{
    match split {
        Split::Train => "train",
        Split::Validation => "val",
        Split::Test => "test",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_names_are_correct() {
        assert_eq!(split_name(&Split::Train), "train");
        assert_eq!(split_name(&Split::Validation), "val");
        assert_eq!(split_name(&Split::Test), "test");
    }
}

pub fn is_train(split: &Split) -> bool {
    matches!(split, Split::Train)
}

#[test]
fn train_check_works() {
    assert!(is_train(&Split::Train));
    assert!(!is_train(&Split::Validation));
    assert!(!is_train(&Split::Test));
}