#[derive(Debug, Clone)]
pub struct Item {
    pub id: u32,
    pub class: String,
    pub path: String,
    pub hash: String,
}

pub fn load_manifest(path: &str) -> Vec<Item> {
    let _ = path;
    vec![]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_manifest_is_valid(){
        let items = load_manifest("dummy.csv");
        assert!(items.is_empty());
    }
}

use std::{fs, vec};

pub fn load_manifest_from_csv(path: &str) -> Result<Vec<Item>, std::io::Error> {
    let contents = fs::read_to_string(path)?;
    let mut items = Vec::new();

    for (idx, lines) in contents.lines().enumerate() {
        if idx == 0 {
            continue;  // skip the header
        }
        if lines.trim().is_empty() {
            continue;
        }

        let parts: Vec<&str> = lines.split(',').collect();
        if parts.len() < 3 {
            continue;
        }
         items.push(Item {
            id: items.len() as u32,
            class: parts[0].to_string(),
            path: parts[1].to_string(),
            hash: parts[2].to_string(),
         });
    }
    Ok(items)
}

pub fn preview_manifest(items: &[Item]) -> Vec<String> {
    items
        .iter()
        .take(3)
        .map(|item| format!("{}: {} -> {}", item.id, item.class, item.path))
        .collect()
}

#[test]
fn preview_manifest_reterns_first_three_items() {
    let items = vec![
        Item {
            id : 1,
            class: "airport".to_string(),
            path: "/tmp/a.jpg".to_string(),
            hash: "hash-1".to_string(),
        },
        Item {
            id : 2,
            class: "forest".to_string(),
            path: "/tmp/b.jpg".to_string(),
            hash: "hash-2".to_string(),
        },
        Item {
            id : 3,
            class: "river".to_string(),
            path: "/tmp/c.jpg".to_string(),
            hash: "hash-3".to_string(),
        },
    ];

    let preview = preview_manifest(&items);

    assert_eq!(preview.len(), 3);
    assert!(preview[0].contains("airport"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn empty_manifest_is_valid() {
        let items = load_manifest("dummy.csv");
        assert!(items.is_empty());
    }

    #[test]
    fn load_manifest_from_csv_reads_rows() {
        let path = "tmp_manifest.csv";

        fs::write(path, "class,path,hash\nairport,/tmp/a.jpg,hash-1\nforest,/tmp/b.jpg,hash-2\n",).unwrap();
        
        let items = load_manifest_from_csv(path).unwrap();

        assert_eq!(items.len(), 2);
        assert_eq!(items[0].class, "airport");
        assert_eq!(items[1].class, "forest");

        fs::remove_file(path).unwrap();
    }
}

pub fn manifest_summary(items: &[Item]) -> (usize, usize) {
    let unique_classes = items.iter().map(|item| item.class.clone()).collect::<std::collections::HashSet<_>>().len();
    (items.len(), unique_classes)
}