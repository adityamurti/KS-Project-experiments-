import argparse
import os
import re
from datasets import load_dataset


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-dl', '--data_list', type=list,
        default=['unfair_tos', 'ag_news', 'dbpedia_14'])  # Diubah di sini
    parser.add_argument('-sl', '--split_list', type=list, default = ['train', 'validation', 'test'])
    parser.add_argument('-ddp', '--data_dir_prefix', type=str, default='data')
    parser.add_argument('-f', '--format', type=str, choices=['linear', 'nn', 'hier'], required=True)
    args = parser.parse_args()
    return args


def data2task(data):
    return 'multi_label' if data not in ['scotus', 'ledgar', 'ag_news', 'dbpedia_14'] else 'multi_class'


def data2hier(data):
    return True if data in ['ecthr_a', 'ecthr_b', 'scotus'] else False


def split2name(split):
    _split2name = {'train': 'train.txt', 'validation': 'valid.txt', 'test': 'test.txt'}
    return _split2name[split]


def get_texts(data, dataset, hier=False):
    if 'ecthr' in data:
        if not hier:
            texts = [' '.join(text) for text in dataset['text']]
        else:
            texts = [' [HIER] '.join(text) for text in dataset['text']]
        return [' '.join(text.split()) for text in texts]
    elif data == 'scotus' and hier:
        texts = [' [HIER] '.join(re.split('\n{2,}', text)) for text in dataset['text']]
        # Huggingface tokenizer ignores newline and tab,
        # so it's okay to replace them with a space here.
        for i in range(len(texts)):
            texts[i] = texts[i].replace('\n', ' ')
            texts[i] = texts[i].replace('\r', ' ')
            texts[i] = texts[i].replace('\t', ' ')
        return texts
    elif data == 'case_hold':
        return [contexts[0] + ' [SEP] '.join(holdings)
                for contexts, holdings in zip(dataset['contexts'], dataset['endings'])]
    
    elif data == 'ag_news':
        return [' '.join((t + " " + d).split()) for t, d in zip(dataset['title'], dataset['description'])]
    elif data == 'dbpedia_14':
        return [' '.join((t + " " + c).split()) for t, c in zip(dataset['title'], dataset['content'])]
    
    # --- ELSE UTAMA TETAP BERADA DI PALING BAWAH ---
    else:
        return [' '.join(text.split()) for text in dataset['text']]


def get_labels(data, dataset, task):
    if task == 'multi_class':
        return list(map(str, dataset['label']))
    else:
        if data == 'eurlex':
            return [' '.join(map(str, [l for l in label if l < 100])) for label in dataset['labels']]
        else:
            return [' '.join(map(str, label)) for label in dataset['labels']]


def save_data(data_path, data):
    # FIX: Tambahkan encoding='utf-8' di sini
    with open(data_path, 'w', encoding='utf-8') as f:
        for text, label in zip(data['text'], data['labels']):
            assert '\n' not in label+text
            assert '\r' not in label+text
            assert '\t' not in label+text
            formatted_instance = '\t'.join([label, text])
            f.write(f'{formatted_instance}\n')

def main():
    args = get_args()
    data_dir = f'{args.data_dir_prefix}_{args.format}'
    os.makedirs(data_dir, exist_ok=True)

    for data in args.data_list:
        if args.format == 'hier' and not data2hier(data):
            continue
        data_path = os.path.join(data_dir, data)
        os.makedirs(data_path, exist_ok=True)
        processed_data = {}

   
        # --- OPTIMASI: Load & Split Data HuggingFace Sekali Saja ---
        if data == 'ag_news':
            full_train = load_dataset('sh0416/ag_news', split='train')
            # FIX: Ubah tipe kolom label menjadi ClassLabel agar bisa di-stratify
            full_train = full_train.class_encode_column('label')
            ag_splits = full_train.train_test_split(test_size=0.1, stratify_by_column='label', seed=42)
            
        elif data == 'dbpedia_14':
            full_train = load_dataset('fancyzhx/dbpedia_14', split='train')
            # BARIS CLASS ENCODE DIHAPUS KARENA SUDAH CLASSLABEL DARI SANANYA
            subset_100k = full_train.train_test_split(train_size=100002, stratify_by_column='label', seed=42)['train']
            db_splits = subset_100k.train_test_split(test_size=0.1, stratify_by_column='label', seed=42)
        # -----------------------------------------------------------
        # -----------------------------------------------------------

        for split in args.split_list:
            if data == 'ag_news':
                if split == 'validation':
                    dataset = ag_splits['test']
                elif split == 'train':
                    dataset = ag_splits['train']
                else:
                    dataset = load_dataset('sh0416/ag_news', split='test')
                    
            elif data == 'dbpedia_14':
                if split == 'validation':
                    dataset = db_splits['test']
                elif split == 'train':
                    dataset = db_splits['train']
                else:
                    dataset = load_dataset('fancyzhx/dbpedia_14', split='test')
            else:
                dataset = load_dataset('coastalcph/lex_glue', data, split=split)
            
            texts = get_texts(data, dataset, hier=args.format == 'hier')
            labels = get_labels(data, dataset, data2task(data))
            assert len(texts) == len(labels)
            
            # --- FILTERING: Drop Zero-Label Samples untuk UNFAIR-ToS ---
            if data == 'unfair_tos':
                filtered_texts = []
                filtered_labels = []
                for t, l in zip(texts, labels):
                    if not l or (isinstance(l, list) and len(l) == 0):
                        continue
                    filtered_texts.append(t)
                    filtered_labels.append(l)
                texts = filtered_texts
                labels = filtered_labels
            # -----------------------------------------------------------
            
            print(f'{data} ({split}): num_instance = {len(texts)}')
            processed_data[split] = {'text': texts, 'labels': labels}

        # format
        if args.format == 'linear':
            # train
            train_path = os.path.join(data_path, split2name('train'))
            train_data = {
                'text': processed_data['train']['text'] + processed_data['validation']['text'],
                'labels': processed_data['train']['labels'] + processed_data['validation']['labels']
            }
            save_data(train_path, train_data)
            # test
            test_path = os.path.join(data_path, split2name('test'))
            test_data = processed_data['test']
            save_data(test_path, test_data)
        elif args.format == 'nn' or args.format == 'hier':
            # train/validation/test
            for split in processed_data:
                split_path = os.path.join(data_path, split2name(split))
                save_data(split_path, processed_data[split])


if __name__ == '__main__':
    main()
