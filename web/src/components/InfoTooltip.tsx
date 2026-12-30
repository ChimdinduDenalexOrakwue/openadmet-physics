import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { InfoIcon } from './Icons.tsx';

const TOOLTIP_OPEN_EVENT = 'openadmet-info-tooltip-open';

interface InfoTooltipProps {
  content: string;
  ariaLabel: string;
  title?: string;
  triggerText?: string;
  align?: 'left' | 'right' | 'center';
  darkSurface?: boolean;
}

export function InfoTooltip({
  content,
  ariaLabel,
  title,
  triggerText,
  align = 'left',
  darkSurface = false,
}: InfoTooltipProps) {
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [pinned, setPinned] = useState(false);
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLSpanElement | null>(null);
  const tipId = useId();

  const open = hovered || focused || pinned;

  const broadcastOpen = () => {
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent(TOOLTIP_OPEN_EVENT, { detail: tipId }));
    }
  };

  useEffect(() => {
    const handleOtherOpen = (e: Event) => {
      const ce = e as CustomEvent<string>;
      if (ce.detail !== tipId) {
        setPinned(false);
        setHovered(false);
        setFocused(false);
      }
    };
    window.addEventListener(TOOLTIP_OPEN_EVENT, handleOtherOpen);
    return () => {
      window.removeEventListener(TOOLTIP_OPEN_EVENT, handleOtherOpen);
    };
  }, [tipId]);

  useLayoutEffect(() => {
    if (!open) return;

    const positionPopover = () => {
      const trigger = triggerRef.current ?? wrapRef.current;
      const el = popoverRef.current;
      if (!trigger || !el) return;

      const triggerRect = trigger.getBoundingClientRect();
      const vw = Math.min(window.innerWidth, document.documentElement.clientWidth || window.innerWidth);
      const vh = Math.min(window.innerHeight, document.documentElement.clientHeight || window.innerHeight);
      const pad = 8;
      const gap = 8;

      // Measure natural dimensions unconstrained by any prior horizontal edge offset
      el.style.left = '0px';
      el.style.top = '0px';
      const popRect = el.getBoundingClientRect();
      const popWidth = popRect.width;
      const popHeight = popRect.height;

      let left: number;
      if (align === 'right') {
        left = triggerRect.right - popWidth;
      } else if (align === 'center') {
        left = triggerRect.left + triggerRect.width / 2 - popWidth / 2;
      } else {
        left = triggerRect.left;
      }
      left = Math.max(pad, Math.min(left, vw - popWidth - pad));

      // Prefer below trigger; automatically flip ABOVE when near the bottom viewport edge
      const flipAbove = triggerRect.bottom + popHeight + 12 > vh;
      let top = flipAbove ? triggerRect.top - popHeight - gap : triggerRect.bottom + gap;
      top = Math.max(pad, Math.min(top, vh - popHeight - pad));

      el.style.left = `${Math.round(left)}px`;
      el.style.top = `${Math.round(top)}px`;
    };

    positionPopover();
    window.addEventListener('resize', positionPopover);
    window.addEventListener('scroll', positionPopover, { passive: true, capture: true });
    return () => {
      window.removeEventListener('resize', positionPopover);
      window.removeEventListener('scroll', positionPopover, { capture: true });
    };
  }, [open, align, content, title]);

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: Event) => {
      const target = e.target as Node | null;
      const inWrap = target ? (wrapRef.current?.contains(target) ?? false) : false;
      const inPop = target ? (popoverRef.current?.contains(target) ?? false) : false;
      if (!inWrap && !inPop) {
        setPinned(false);
        setHovered(false);
        setFocused(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPinned(false);
        setHovered(false);
        setFocused(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('touchstart', handleOutside, { passive: true });
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('touchstart', handleOutside);
      document.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  const triggerClass = [
    'info-trigger',
    triggerText ? 'info-trigger-with-text' : '',
    darkSurface ? 'info-trigger-dark' : '',
  ]
    .filter(Boolean)
    .join(' ');

  const popoverNode =
    open && typeof document !== 'undefined'
      ? createPortal(
          <span
            ref={popoverRef}
            id={tipId}
            className="info-popover"
            role="tooltip"
            onMouseEnter={() => setHovered(true)}
            onMouseLeave={(e) => {
              const next = e.relatedTarget as Node | null;
              if (!wrapRef.current?.contains(next)) {
                setHovered(false);
              }
            }}
          >
            {title && <strong className="info-popover-title">{title}</strong>}
            {content}
          </span>,
          document.body
        )
      : null;

  return (
    <span
      ref={wrapRef}
      className="info-popover-wrap"
      onMouseEnter={() => {
        broadcastOpen();
        setHovered(true);
      }}
      onMouseLeave={(e) => {
        const next = e.relatedTarget as Node | null;
        if (!popoverRef.current?.contains(next)) {
          setHovered(false);
        }
      }}
      onFocus={() => {
        broadcastOpen();
        setFocused(true);
      }}
      onBlur={(e) => {
        const next = e.relatedTarget as Node | null;
        if (!wrapRef.current?.contains(next) && !popoverRef.current?.contains(next)) {
          setFocused(false);
        }
      }}
    >
      <button
        ref={triggerRef}
        type="button"
        className={triggerClass}
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-describedby={open ? tipId : undefined}
        onClick={(e) => {
          e.stopPropagation();
          if (pinned) {
            setPinned(false);
            setHovered(false);
            setFocused(false);
          } else {
            broadcastOpen();
            setPinned(true);
          }
        }}
      >
        {triggerText && <span>{triggerText}</span>}
        <InfoIcon />
      </button>
      {popoverNode}
    </span>
  );
}
