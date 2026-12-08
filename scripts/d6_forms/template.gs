const CARDS_FOLDER_ID = '';
const STUDENT_CONTACT = '';
const SUPERVISOR_CONTACT = '';
const ETHICS_CONTACT = '';

const PARTICIPANT_TITLE = 'Explanation formats study';
const TIME_BUDGET_MS = 4 * 60 * 1000;
const D = /*__DATA__*/null;


function checkSetup() {
  const missing = [['CARDS_FOLDER_ID', CARDS_FOLDER_ID], ['STUDENT_CONTACT', STUDENT_CONTACT],
                   ['SUPERVISOR_CONTACT', SUPERVISOR_CONTACT], ['ETHICS_CONTACT', ETHICS_CONTACT]]
    .filter(([, v]) => !v.trim()).map(([k]) => k);
  if (missing.length) throw new Error('Fill in at the top of the script: ' + missing.join(', '));
  const files = cardFiles_();
  const need = [];
  for (let k = 1; k <= 6; k++) need.push('TRAIN_0' + k + '.png');
  for (let g = 1; g <= 6; g++) for (let p = 1; p <= 24; p++) need.push('G' + g + '_' + pad_(p) + '.png');
  const absent = need.filter(n => !files[n]);
  if (absent.length) throw new Error(absent.length + ' card images missing from the Drive folder, e.g. ' + absent.slice(0, 5).join(', '));
  Logger.log('Setup OK: all 150 card images found, contacts filled in.');
  return files;
}


function buildAllForms() {
  const start = Date.now();
  const files = checkSetup();
  const props = PropertiesService.getScriptProperties();
  for (let g = 1; g <= 6; g++) {
    if (props.getProperty('form_' + g)) continue;
    if (!buildForm_(g, files, props, start)) {
      Logger.log('Paused while building group ' + g + ' (' + props.getProperty('next_' + g) + ' of ' +
                 ops_(g).length + ' steps done). Run buildAllForms again to continue.');
      return;
    }
  }
  Logger.log('All six forms built. Run listForms for the links.');
}

function listForms() {
  const props = PropertiesService.getScriptProperties();
  for (let g = 1; g <= 6; g++) {
    const id = props.getProperty('form_' + g);
    if (!id) { Logger.log('Group ' + g + ': not built yet'); continue; }
    const f = FormApp.openById(id);
    Logger.log('Group ' + g + ' | participant link: ' + f.getPublishedUrl() + ' | edit: ' + f.getEditUrl() +
               ' | items: ' + f.getItems().length + ' | responses: ' + f.getResponses().length);
  }
}

function deletePilotResponses() {
  const g = 1;
  const id = PropertiesService.getScriptProperties().getProperty('form_' + g);
  const f = FormApp.openById(id);
  const n = f.getResponses().length;
  f.deleteAllResponses();
  Logger.log('Deleted ' + n + ' responses from group ' + g + '.');
}

function buildForm_(g, files, props, start) {
  const ops = ops_(g);
  const id = props.getProperty('building_' + g);
  const saved = props.getProperty('next_' + g);
  let form, next;
  if (id && saved !== null) {
    form = FormApp.openById(id);
    next = Number(saved);
  } else {
    if (id) { try { DriveApp.getFileById(id).setTrashed(true); } catch (e) {} }
    form = createForm_(g);
    props.setProperty('building_' + g, form.getId());
    props.setProperty('next_' + g, '0');
    next = 0;
  }
  for (let i = next; i < ops.length; i++) {
    if (Date.now() - start > TIME_BUDGET_MS) return false;
    applyOp_(form, ops[i], files);
    props.setProperty('next_' + g, String(i + 1));
  }
  try { form.setPublished(true); } catch (e) {}
  form.setAcceptingResponses(true);
  props.setProperty('form_' + g, form.getId());
  props.deleteProperty('building_' + g);
  props.deleteProperty('next_' + g);
  Logger.log('Built group ' + g + ': ' + form.getPublishedUrl());
  return true;
}

function createForm_(g) {
  const form = FormApp.create('D6 study - group ' + g);
  DriveApp.getFileById(form.getId()).setName('D6 study - group ' + g);
  form.setTitle(PARTICIPANT_TITLE)
      .setDescription(D.info.replace('{{CONTACT}}', STUDENT_CONTACT + ' · supervisor: ' + SUPERVISOR_CONTACT +
                                     ' · ethics: ' + ETHICS_CONTACT))
      .setCollectEmail(false)
      .setIsQuiz(false)
      .setShuffleQuestions(false)
      .setProgressBar(true)
      .setAllowResponseEdits(false)
      .setLimitOneResponsePerUser(false)
      .setShowLinkToRespondAgain(false)
      .setPublishingSummary(false)
      .setConfirmationMessage('Thank you. Your answers have been recorded.');
  try { form.setRequireLogin(false); } catch (e) {}
  return form;
}

function ops_(g) {
  const ops = [];
  let section = null, pendingTraining = null;
  const flushTraining = () => {
    if (!pendingTraining) return;
    ops.push({k: 'page', title: 'Practice card ' + Number(pendingTraining.slice(1)) + ': answers', help: ''});
    ops.push({k: 'header', title: 'Correct answers', help: D.training[pendingTraining]});
    pendingTraining = null;
  };
  for (const it of D.items) {
    if (it.section !== section) {
      flushTraining();
      section = it.section;
      if (section === 'About you' || section === 'Debrief') ops.push({k: 'page', title: section, help: ''});
      if (section === 'Briefing') ops.push({k: 'page', title: 'Briefing', help: D.briefing});
    }
    if (it.type === 'Title and description') continue;
    if (it.image) {
      flushTraining();
      const m = it.id.match(/^T0(\d)_/);
      if (m) {
        ops.push({k: 'page', title: 'Practice card ' + m[1] + ' of 6',
                  help: 'A practice card. The correct answers are shown on the next page.'});
        pendingTraining = 'T0' + m[1];
      } else {
        ops.push({k: 'page', title: 'Card ' + Number(it.id.slice(1, 3)) + ' of 24',
                  help: 'For Q1, answer what the model does, not what you think it should do.'});
      }
      ops.push({k: 'image', name: it.image.replace('{group}', String(g))});
    }
    if (it.notes.indexOf('Start a NEW section') === 0) {
      ops.push({k: 'page', title: 'About the explanation format you just used',
                help: 'These questions are about the last four cards, which all used the same format.'});
    }
    ops.push({k: 'item', it: it});
  }
  flushTraining();
  return ops;
}

function applyOp_(form, op, files) {
  if (op.k === 'page') {
    const p = form.addPageBreakItem().setTitle(op.title);
    if (op.help) p.setHelpText(op.help);
  } else if (op.k === 'header') {
    form.addSectionHeaderItem().setTitle(op.title).setHelpText(op.help);
  } else if (op.k === 'image') {
    form.addImageItem().setImage(files[op.name].getBlob()).setAlignment(FormApp.Alignment.CENTER);
  } else {
    addItem_(form, op.it);
  }
}

function addItem_(form, it) {
  const opts = it.options ? it.options.split('|') : [];
  if (it.type === 'Multiple choice') {
    const q = form.addMultipleChoiceItem().setTitle(it.title).setRequired(it.required);
    if (it.id === 'CONSENT1') {
      q.setChoices([q.createChoice('Yes', FormApp.PageNavigationType.CONTINUE),
                    q.createChoice('No', FormApp.PageNavigationType.SUBMIT)]);
    } else {
      q.setChoiceValues(opts);
    }
  } else if (it.type === 'Linear scale') {
    const labels = scaleLabels_(it);
    form.addScaleItem().setTitle(it.title).setRequired(it.required)
        .setBounds(Number(opts[0]), Number(opts[opts.length - 1])).setLabels(labels[0], labels[1]);
  } else if (it.type === 'Paragraph') {
    form.addParagraphTextItem().setTitle(it.title).setRequired(it.required);
  } else if (it.type === 'Multiple choice grid') {
    const parts = it.options.split(';');
    const rows = parts[0].replace('Rows:', '').trim().split('|').map(s => s.trim());
    const cols = parts[1].replace('Columns:', '').trim().split('|').map(s => s.trim());
    form.addGridItem().setTitle(it.title).setRows(rows).setColumns(cols).setRequired(true)
        .setValidation(FormApp.createGridValidation().requireLimitOneResponsePerColumn().build());
  } else {
    throw new Error('Unknown item type ' + it.type + ' for ' + it.id);
  }
}

function scaleLabels_(it) {
  for (const text of [it.notes, it.title]) {
    const m = text.match(/1 = ([^,]+), \d = ([^)]+)/);
    if (m) return [m[1].trim(), m[2].trim()];
  }
  return ['not at all', 'extremely'];
}

function cardFiles_() {
  const out = {};
  const it = DriveApp.getFolderById(CARDS_FOLDER_ID).getFiles();
  while (it.hasNext()) { const f = it.next(); out[f.getName()] = f; }
  return out;
}

function pad_(p) { return p < 10 ? '0' + p : String(p); }
